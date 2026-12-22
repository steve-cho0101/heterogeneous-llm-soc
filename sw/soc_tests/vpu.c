// vpu.c: every VPU command against the C op (sw/llm/ops.c, bit-exact with
// ref/fixed_ops.py) on random data, at lengths around the lane and beat
// edges. Constants and LUTs come from the model image (+IMAGE=, small model).
//   - inputs at odd addresses (the VPU realigns), outputs past n untouched
//   - values of every magnitude (saturation, tiny norms), argmax ties
//   - quantize groups: contiguous padded rows (K), strided bytes (V)
//   - a bad command: STATUS bit 0, still completes
#include "soc.h"
#include "ops.h"
#include "llm.h"

#define IMG ((const llm_header_t *)SHARED_BASE)
#define AT(type, off) ((type)(SHARED_BASE + (off)))

#define XA  ((int32_t *)(SHARED_BASE + 0x800000))     // inputs
#define XB  ((int32_t *)(SHARED_BASE + 0x810000))
#define XC  ((int32_t *)(SHARED_BASE + 0x820000))
#define Y   ((int32_t *)(SHARED_BASE + 0x830000))     // VPU output
#define SC  ((int32_t *)(SHARED_BASE + 0x840000))     // VPU scales
#define BIG ((int32_t *)(SHARED_BASE + 0x900000))     // argmax input
#define GUARD 0x5EA1ED00u

static int32_t ref[1024], rs_m[1024], rs_e[1024];
static int8_t  ref8[1024];
static uint32_t seed = 777, n_vpu, err, fails, z;

static uint32_t rnd(void) { seed = seed * 1664525u + 1013904223u; return seed ^ (seed >> 15); }

// Any magnitude: a random number of bits, either sign
static int32_t val(void)
{
    int32_t v = (int32_t)(rnd() >> (rnd() % 32));
    return (rnd() & 1) ? -v : v;
}

static void fill(int32_t *p, uint32_t n, int32_t (*f)(void))
{
    volatile int32_t *q = p;
    for (uint32_t i = 0; i < n; i++) q[i] = f();
}

static void guard(int32_t *p, uint32_t words)
{
    volatile int32_t *q = p;
    for (uint32_t i = 0; i < words; i++) q[i] = (int32_t)(GUARD + i);
}

static void run(uint32_t op, const uint32_t *arg, uint32_t nargs)
{
    soc_cmd(UNIT_VPU, op, 0, 0, arg, nargs);
    z = soc_wait(UNIT_VPU, ++n_vpu);
}

// Results are read through YD: addresses dependent on the last DONE read
#define YD soc_after(Y, z)

static void report(const char *name, uint32_t n, int bad)
{
    if (!bad) return;
    fails++;
    soc_puts("vpu: ");
    soc_puts(name);
    soc_puts(" n=");
    soc_putu(n);
    soc_puts(" FAIL\n");
}

// Compare n words of the output, and the guard words after them
static int cmp32(const int32_t *want, uint32_t n)
{
    volatile int32_t *y = YD;
    int bad = 0;
    for (uint32_t i = 0; i < n; i++) bad |= y[i] != want[i];
    for (uint32_t i = n; i < ((n + 15) & ~15u); i++) bad |= (uint32_t)y[i] != GUARD + i;
    return bad;
}

static int32_t small_q(void) { return (int32_t)(rnd() % 4000) - 2000; }
static int32_t pair_m(void) { return (int32_t)(0x40000000u + (rnd() & 0x3FFFFFFFu)); }
static int32_t tie(void) { return (int32_t)(rnd() % 40) - 20; }

static const uint32_t lens[] = {1, 2, 15, 16, 17, 48, 64, 288, 768, 1024};
#define NLENS (sizeof lens / sizeof lens[0])

int main(void)
{
    const llm_header_t *H = IMG;
    ops_consts_t c = {H->log2e, H->inv127_m, H->inv127_e, H->rms_eps, (int)H->exp2_bits,
                      (int)H->sig_range, (int)H->sig_step_bits,
                      AT(const uint32_t *, H->exp2_lut), AT(const uint32_t *, H->sig_lut)};
    ops_init(&c);

    for (uint32_t li = 0; li < NLENS; li++) {
        uint32_t n = lens[li];
        int32_t *xa = XA + 3, *xb = XB + 5, *xc = XC + 1;     // inputs not beat aligned

        // DEQUANT: int8 in
        {
            int8_t *q = (int8_t *)XA + 7;
            for (uint32_t i = 0; i < n; i++) ((volatile int8_t *)q)[i] = (int8_t)rnd();
            int32_t m = pair_m(), e = 17 + (int32_t)(rnd() % 24);
            guard(Y, 1040);
            uint32_t arg[] = {SOC_PTR(q), n, (uint32_t)m, (uint32_t)e, SOC_PTR(Y)};
            run(VOP_DEQUANT, arg, 5);
            op_dequant(q, (int)n, m, e, ref);
            report("dequant", n, cmp32(ref, n));
        }

        // ADD, SILU_MUL, MULSC
        {
            fill(xa, n, val);
            fill(xb, n, val);
            guard(Y, 1040);
            uint32_t arg[] = {SOC_PTR(xa), SOC_PTR(xb), n, SOC_PTR(Y)};
            run(VOP_ADD, arg, 4);
            op_add(xa, xb, (int)n, ref);
            report("add", n, cmp32(ref, n));

            guard(Y, 1040);
            uint32_t sarg[] = {SOC_PTR(xa), SOC_PTR(xb), n, SOC_PTR(Y), H->sig_lut + SHARED_BASE,
                               H->sig_range, H->sig_step_bits};
            run(VOP_SILU, sarg, 7);
            op_silu_mul(xa, xb, (int)n, ref);
            report("silu_mul", n, cmp32(ref, n));

            fill(xb, n, pair_m);
            for (uint32_t i = 0; i < n; i++) ((volatile int32_t *)xc)[i] = 9 + (int32_t)(rnd() % 40);
            guard(Y, 1040);
            uint32_t marg[] = {SOC_PTR(xa), SOC_PTR(xb), SOC_PTR(xc), n, (uint32_t)H->p_frac, SOC_PTR(Y)};
            run(VOP_MULSC, marg, 6);
            op_mul_scales(xa, xb, xc, 1, (int)n, H->p_frac, ref);
            report("mul_scales", n, cmp32(ref, n));
        }

        // RMSNORM: also tiny and huge vectors
        for (int k = 0; k < 3; k++) {
            if (k == 0) fill(xa, n, val);
            else if (k == 1) fill(xa, n, tie);
            else for (uint32_t i = 0; i < n; i++) ((volatile int32_t *)xa)[i] = (i & 1) ? -2147483647 - 1 : 2147483647;
            fill(xb, n, small_q);
            guard(Y, 1040);
            uint32_t arg[] = {SOC_PTR(xa), SOC_PTR(xb), n, SOC_PTR(Y), (uint32_t)H->rms_eps};
            run(VOP_RMSNORM, arg, 5);
            op_rmsnorm(xa, xb, (int)n, ref);
            report("rmsnorm", n, cmp32(ref, n));
        }

        // SOFTMAX: scores of any size, and ties
        for (int k = 0; k < 2; k++) {
            fill(xa, n, k ? tie : val);
            guard(Y, 1040);
            uint32_t arg[] = {SOC_PTR(xa), n, SOC_PTR(Y), H->exp2_lut + SHARED_BASE, (uint32_t)H->log2e,
                              H->exp2_bits};
            run(VOP_SOFTMAX, arg, 6);
            op_softmax(xa, (int)n, ref);
            report("softmax", n, cmp32(ref, n));
        }

        // ROPE: heads of 16 and 48; cos/sin rows at odd word addresses
        for (uint32_t hs = 16; hs <= 48; hs += 32) {
            if (n % hs) continue;
            fill(xa, n, val);
            for (uint32_t i = 0; i < hs / 2; i++) {
                ((volatile int32_t *)xb)[i] = (int32_t)(rnd() % (2u << 30)) - (1 << 30);
                ((volatile int32_t *)xc)[i] = (int32_t)(rnd() % (2u << 30)) - (1 << 30);
            }
            guard(Y, 1040);
            uint32_t arg[] = {SOC_PTR(xa), SOC_PTR(xb), SOC_PTR(xc), n, hs, SOC_PTR(Y)};
            run(VOP_ROPE, arg, 6);
            for (uint32_t i = 0; i < n; i++) ref[i] = ((volatile int32_t *)xa)[i];
            op_rope(ref, xb, xc, (int)n, (int)hs);
            report("rope", n, cmp32(ref, n));
        }

        // QUANTIZE: one group; groups of 16 into padded rows (K); strided bytes (V)
        for (int k = 0; k < 3; k++) {
            uint32_t group = k == 0 ? n : 16, es = k == 2 ? 64 : 1;
            uint32_t gs = k == 0 ? 0 : k == 1 ? 64 : group * es, sgs = k == 2 ? 4 * 7 : 4;
            if (n % group) continue;
            fill(xa, n, k == 1 ? tie : val);
            // Guard the whole output area (V layout: up to 64 KiB)
            uint32_t span = ((n / group - 1) * gs + group * es + 3) / 4 + 1;
            for (uint32_t i = 0; i < span; i++) ((volatile uint32_t *)Y)[i] = GUARD;
            uint32_t arg[] = {SOC_PTR(xa), n, group, SOC_PTR(Y), es, gs, SOC_PTR(SC + 1), SOC_PTR(SC + 8193),
                              sgs, (uint32_t)H->inv127_m, (uint32_t)H->inv127_e};
            run(VOP_QUANTIZE, arg, 11);
            volatile int8_t *qo = (int8_t *)YD;
            volatile int32_t *sc = soc_after(SC, z);
            int bad = 0;
            for (uint32_t g = 0; g < n / group; g++) {
                op_quantize(xa + g * group, (int)group, (int)group, ref8, 1, &rs_m[g], &rs_e[g]);
                for (uint32_t i = 0; i < group; i++) bad |= qo[g * gs + i * es] != ref8[i];
                if (es != 1) bad |= qo[g * gs + 1] != (int8_t)(GUARD >> 8);       // between strided bytes
                bad |= sc[1 + g * sgs / 4] != rs_m[g];
                bad |= sc[8193 + g * sgs / 4] != rs_e[g];
            }
            if (es == 1 && group % 4 == 0) bad |= ((volatile uint32_t *)qo)[(((n / group) - 1) * gs + group) / 4] != GUARD;
            report(k == 0 ? "quantize (one group)" : k == 1 ? "quantize (K rows)" : "quantize (V bytes)", n, bad);
        }
    }

    // ARGMAX: several chunks of MAX_N, ties (the first wins)
    {
        static const uint32_t an[] = {1, 17, 1024, 1025, 5000};
        for (uint32_t k = 0; k < 5; k++) {
            uint32_t n = an[k];
            fill(BIG + 1, n, k == 4 ? val : tie);
            ((volatile int32_t *)Y)[3] = -1;
            uint32_t arg[] = {SOC_PTR(BIG + 1), n, SOC_PTR(Y + 3)};
            run(VOP_ARGMAX, arg, 3);
            report("argmax", n, ((volatile int32_t *)YD)[3] != op_argmax(BIG + 1, (int)n));
        }
    }

    // A bad command: output not 64-byte aligned
    if (UNIT_REG(UNIT_VPU, REG_STATUS) != 0) err |= 1;
    uint32_t arg[] = {SOC_PTR(XA), SOC_PTR(XB), 16, SOC_PTR(Y + 1)};
    run(VOP_ADD, arg, 4);
    if (UNIT_REG(UNIT_VPU, REG_STATUS) != 1) err |= 2;

    if (fails) err |= 4;
    soc_puts(err ? "vpu: FAIL " : "vpu: ok ");
    soc_putu(err);
    soc_puts(", ");
    soc_putu(n_vpu);
    soc_puts(" commands\n");
    return (int)err;
}
