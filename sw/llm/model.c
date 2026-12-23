// model.c - the forward pass and greedy generation, in the same order as
// ref/fixed_model.py and ref/run.py (generate).
//
// Scratch area after the image (shared range, uncached), laid out so every
// NPU operand is 64-byte aligned (HSP: a head's K row padded to 64 bytes):
//
//   K    [layer][head][pos][HSP]    int8, rows for the score matvec
//   V^T  [layer][dim][seq]          int8, rows for the weighted-sum matvec
//   k_m, k_e, v_m, v_e [layer][head][pos]   int32 scale pairs
//   logits [vocab]                  int32
//   vectors (LLM_NPU only)          everything the NPU reads or writes
//
// Built with LLM_NPU, the matvecs run on the NPU (rtl/npu.sv). The CPU reads
// an NPU result after soc_wait() (it ends with a fence), and fences before a
// matvec that reads what it wrote (sw/common/soc.h). Without LLM_NPU the small vectors are
// in .bss (cached) and op_matvec does the work: the CPU-only baseline. With
// LLM_VPU as well, the element-wise ops run on the VPU too.

#include "llm.h"
#include "ops.h"

#define MAX_DIM    288
#define MAX_HIDDEN 768
#define MAX_SEQ    256
#define MAX_HEADS  8
#define BOS        1

static const llm_header_t *H;

static int32_t *x, *xb, *q, *k, *v, *att, *h1, *h3, *g, *s, *p, *pv, *logits;
static int8_t  *x8, *q8, *p8;

static int8_t  *K, *VT;
static int32_t *k_m, *k_e, *v_m, *v_e;

#define AT(type, off) ((type)(llm_image + (off)))

// LLM_PROF (with LLM_NPU): cycles per kind of work, printed at the end
#ifdef LLM_PROF
enum { P_MV, P_NORM, P_QUANT, P_ROPE, P_SOFTMAX, P_SCALES, P_SILU, P_ADD, P_DEQUANT, P_ARGMAX, P_HASH, P_N };
static const char *const prof_name[P_N] = {"matvec", "rmsnorm", "quantize", "rope", "softmax",
                                           "mul_scales", "silu_mul", "add", "dequant", "argmax", "hash"};
static uint64_t prof[P_N];
#define PROF(k, stmt) do { uint64_t t0_ = soc_cycles(); stmt; prof[k] += soc_cycles() - t0_; } while (0)
#else
#define PROF(k, stmt) stmt
#endif

#ifdef LLM_NPU
#include "soc.h"

static uint32_t npu_n;                  // NPU commands issued

#ifdef LLM_VPU
// The units order themselves: each NPU command waits for every VPU command
// issued before it, and each VPU command for every NPU command. Matvecs read
// their vector scale where the VPU's quantize wrote it, so the CPU waits only
// for the token.
static uint32_t vpu_n;                  // VPU commands issued
typedef const int32_t *vs_t;            // vector scale: where it is

static void mv(const int8_t *w, int ws, int rows, int cols, const int8_t *in,
               const int32_t *rm, const int32_t *re, int ss, vs_t vm, vs_t ve, int32_t *out) {
    soc_matvec(w, (uint32_t)ws, (uint32_t)rows, (uint32_t)cols, in, rm, re, (uint32_t)ss,
               vm, ve, out, UNIT_VPU, vpu_n);
    npu_n++;
}

static void vcmd(uint32_t op, const uint32_t *arg, uint32_t nargs) {
    soc_cmd(UNIT_VPU, op, UNIT_NPU, npu_n, arg, nargs);
    vpu_n++;
}

static void vsync(void) { soc_wait(UNIT_VPU, vpu_n); }
#else
typedef int32_t vs_t;                   // vector scale: the value
static int32_t *vsc;                    // ... put in shared memory for the NPU

static void mv(const int8_t *w, int ws, int rows, int cols, const int8_t *in,
               const int32_t *rm, const int32_t *re, int ss, vs_t vm, vs_t ve, int32_t *out) {
    vsc[0] = vm;
    vsc[1] = ve;
    soc_fence();                        // the scale and the CPU's vectors reach memory first
    PROF(P_MV, soc_matvec(w, (uint32_t)ws, (uint32_t)rows, (uint32_t)cols, in, rm, re, (uint32_t)ss,
                          vsc, vsc + 1, out, 0, 0);
               soc_wait(UNIT_NPU, ++npu_n));
}
#endif
#else
#define mv op_matvec
typedef int32_t vs_t;
#endif

static void matvec(const llm_matrix_t *mat, int rows, int cols, const int8_t *in,
                   vs_t vm, vs_t ve, int32_t *out) {
    mv(AT(const int8_t *, mat->w), (int)A64(cols), rows, cols, in, AT(const int32_t *, mat->m),
       AT(const int32_t *, mat->e), 1, vm, ve, out);
}


static uint32_t hash = 0x811C9DC5u;

static void hash_logits(const int32_t *l, int n) {
    for (int i = 0; i < n; i++) {
        uint32_t w = (uint32_t)l[i];
        for (int b = 0; b < 4; b++) hash = (hash ^ ((w >> (8 * b)) & 0xFF)) * 0x01000193u;
    }
}

#ifdef LLM_VPU
static int32_t *sc;                     // values the VPU writes for the CPU (scales, the token)
static int32_t *qsm, *qse;              // q's scale per head

#define P SOC_PTR

// Quantize to x8; its scale goes to sc[0], sc[1], where the next matvecs read it
static void quant_x8(const int32_t *in, int n) {
    uint32_t a[] = {P(in), (uint32_t)n, (uint32_t)n, P(x8), 1, 0, P(sc), P(sc + 1), 0,
                    (uint32_t)H->inv127_m, (uint32_t)H->inv127_e};
    vcmd(VOP_QUANTIZE, a, 11);
}

static void vquant(const int32_t *in, int n, int group, const void *q, int es, int gs,
                   const int32_t *sm, const int32_t *se, int sgs) {
    uint32_t a[] = {P(in), (uint32_t)n, (uint32_t)group, P(q), (uint32_t)es, (uint32_t)gs, P(sm), P(se),
                    (uint32_t)sgs, (uint32_t)H->inv127_m, (uint32_t)H->inv127_e};
    vcmd(VOP_QUANTIZE, a, 11);
}

static void vrmsnorm(const int32_t *in, uint32_t w, int n, int32_t *out) {
    uint32_t a[] = {P(in), P(AT(const int32_t *, w)), (uint32_t)n, P(out), (uint32_t)H->rms_eps};
    vcmd(VOP_RMSNORM, a, 5);
}

static void v2(uint32_t op, const int32_t *in0, const int32_t *in1, int n, int32_t *out) {
    uint32_t a[] = {P(in0), P(in1), (uint32_t)n, P(out)};
    if (op == VOP_SILU) {
        uint32_t b[] = {P(in0), P(in1), (uint32_t)n, P(out), P(AT(const uint32_t *, H->sig_lut)),
                        H->sig_range, H->sig_step_bits};
        vcmd(op, b, 7);
    } else vcmd(op, a, 4);
}

static void forward(int token, int pos) {
    const int dim = H->dim, hid = H->hidden, nh = H->n_heads, hs = dim / nh, seq = H->seq_len;
    const int hsp = (int)A64(hs);
    const llm_layer_t *layers = AT(const llm_layer_t *, H->layers);
    const int32_t *cos = AT(const int32_t *, H->rope_cos) + pos * (hs / 2);
    const int32_t *sin = AT(const int32_t *, H->rope_sin) + pos * (hs / 2);
    vs_t m = sc, e = sc + 1;            // x8's scale

    {
        uint32_t a[] = {P(AT(const int8_t *, H->emb_w) + token * A64(dim)), (uint32_t)dim,
                        (uint32_t)AT(const int32_t *, H->emb_m)[token],
                        (uint32_t)AT(const int32_t *, H->emb_e)[token], P(x)};
        vcmd(VOP_DEQUANT, a, 5);
    }

    for (int l = 0; l < (int)H->n_layers; l++) {
        const llm_layer_t *L = &layers[l];
        int8_t  *Kl = K + l * nh * seq * hsp, *VTl = VT + l * dim * seq;
        int32_t *kml = k_m + l * nh * seq, *kel = k_e + l * nh * seq;
        int32_t *vml = v_m + l * nh * seq, *vel = v_e + l * nh * seq;

        vrmsnorm(x, L->rms_att, dim, xb);
        quant_x8(xb, dim);
        matvec(&L->wq, dim, dim, x8, m, e, q);
        matvec(&L->wk, dim, dim, x8, m, e, k);
        matvec(&L->wv, dim, dim, x8, m, e, v);
        for (int i = 0; i < 2; i++) {
            int32_t *t = i ? k : q;
            uint32_t a[] = {P(t), P(cos), P(sin), (uint32_t)dim, (uint32_t)hs, P(t)};
            vcmd(VOP_ROPE, a, 6);
        }
        // Per head: K rows, V^T columns (strided bytes), q (its scales per head)
        vquant(k, dim, hs, Kl + pos * hsp, 1, seq * hsp, kml + pos, kel + pos, 4 * seq);
        vquant(v, dim, hs, VTl + pos, seq, hs * seq, vml + pos, vel + pos, 4 * seq);
        vquant(q, dim, hs, q8, 1, hsp, qsm, qse, 4);

        for (int h = 0; h < nh; h++) {
            mv(Kl + h * seq * hsp, hsp, pos + 1, hs, q8 + h * hsp, kml + h * seq, kel + h * seq, 1,
               qsm + h, qse + h, s);
            {
                uint32_t a[] = {P(s), (uint32_t)(pos + 1), P(p), P(AT(const uint32_t *, H->exp2_lut)),
                                (uint32_t)H->log2e, H->exp2_bits};
                vcmd(VOP_SOFTMAX, a, 6);
            }
            {
                uint32_t a[] = {P(p), P(vml + h * seq), P(vel + h * seq), (uint32_t)(pos + 1),
                                (uint32_t)H->p_frac, P(pv)};
                vcmd(VOP_MULSC, a, 6);
            }
            vquant(pv, pos + 1, pos + 1, p8, 1, 0, sc + 2, sc + 3, 0);
            mv(VTl + h * hs * seq, seq, hs, pos + 1, p8, &H->p_row_m, &H->p_row_e, 0,
               sc + 2, sc + 3, att + h * hs);
        }

        quant_x8(att, dim);
        matvec(&L->wo, dim, dim, x8, m, e, xb);
        v2(VOP_ADD, x, xb, dim, x);

        vrmsnorm(x, L->rms_ffn, dim, xb);
        quant_x8(xb, dim);
        matvec(&L->w1, hid, dim, x8, m, e, h1);
        matvec(&L->w3, hid, dim, x8, m, e, h3);
        v2(VOP_SILU, h1, h3, hid, g);
        quant_x8(g, hid);
        matvec(&L->w2, dim, hid, x8, m, e, xb);
        v2(VOP_ADD, x, xb, dim, x);
    }
}

// x to logits
static void classify(void) {
    const int dim = H->dim;
    vrmsnorm(x, H->rms_final, dim, xb);
    quant_x8(xb, dim);
    llm_matrix_t emb = {H->emb_w, H->emb_m, H->emb_e};
    matvec(&emb, H->vocab, dim, x8, sc, sc + 1, logits);
}

// The next token, by the VPU; after it, the logits are readable
static int argmax_logits(void) {
    uint32_t a[] = {P(logits), H->vocab, P(sc + 4)};
    vcmd(VOP_ARGMAX, a, 3);
    vsync();
    return sc[4];
}
#else
static int32_t qs_m[MAX_HEADS], qs_e[MAX_HEADS];

static void quant(const int32_t *in, int n, int32_t *m, int32_t *e) {
    op_quantize(in, n, n, x8, 1, m, e);
}

static void forward(int token, int pos) {
    const int dim = H->dim, hid = H->hidden, nh = H->n_heads, hs = dim / nh, seq = H->seq_len;
    const int hsp = (int)A64(hs);
    const llm_layer_t *layers = AT(const llm_layer_t *, H->layers);
    const int32_t *cos = AT(const int32_t *, H->rope_cos) + pos * (hs / 2);
    const int32_t *sin = AT(const int32_t *, H->rope_sin) + pos * (hs / 2);
    int32_t m, e;

    PROF(P_DEQUANT, op_dequant(AT(const int8_t *, H->emb_w) + token * A64(dim), dim,
               AT(const int32_t *, H->emb_m)[token], AT(const int32_t *, H->emb_e)[token], x));

    for (int l = 0; l < (int)H->n_layers; l++) {
        const llm_layer_t *L = &layers[l];
        int8_t  *Kl = K + l * nh * seq * hsp, *VTl = VT + l * dim * seq;
        int32_t *kml = k_m + l * nh * seq, *kel = k_e + l * nh * seq;
        int32_t *vml = v_m + l * nh * seq, *vel = v_e + l * nh * seq;

        PROF(P_NORM, op_rmsnorm(x, AT(const int32_t *, L->rms_att), dim, xb));
        PROF(P_QUANT, quant(xb, dim, &m, &e));
        matvec(&L->wq, dim, dim, x8, m, e, q);
        matvec(&L->wk, dim, dim, x8, m, e, k);
        matvec(&L->wv, dim, dim, x8, m, e, v);
        PROF(P_ROPE, op_rope(q, cos, sin, dim, hs));
        PROF(P_ROPE, op_rope(k, cos, sin, dim, hs));

        // Per head (quantizing each head alone is the same as groups of hs)
        for (int h = 0; h < nh; h++) {
            PROF(P_QUANT, op_quantize(k + h * hs, hs, hs, Kl + (h * seq + pos) * hsp, 1,
                        kml + h * seq + pos, kel + h * seq + pos));
            PROF(P_QUANT, op_quantize(v + h * hs, hs, hs, VTl + h * hs * seq + pos, seq,
                        vml + h * seq + pos, vel + h * seq + pos));
            PROF(P_QUANT, op_quantize(q + h * hs, hs, hs, q8 + h * hsp, 1, qs_m + h, qs_e + h));
        }
        for (int h = 0; h < nh; h++) {
            mv(Kl + h * seq * hsp, hsp, pos + 1, hs, q8 + h * hsp, kml + h * seq, kel + h * seq, 1,
               qs_m[h], qs_e[h], s);
            PROF(P_SOFTMAX, op_softmax(s, pos + 1, p));
            PROF(P_SCALES, op_mul_scales(p, vml + h * seq, vel + h * seq, 1, pos + 1, H->p_frac, pv));
            PROF(P_QUANT, op_quantize(pv, pos + 1, pos + 1, p8, 1, &m, &e));
            mv(VTl + h * hs * seq, seq, hs, pos + 1, p8, &H->p_row_m, &H->p_row_e, 0,
               m, e, att + h * hs);
        }

        PROF(P_QUANT, quant(att, dim, &m, &e));
        matvec(&L->wo, dim, dim, x8, m, e, xb);
        PROF(P_ADD, op_add(x, xb, dim, x));

        PROF(P_NORM, op_rmsnorm(x, AT(const int32_t *, L->rms_ffn), dim, xb));
        PROF(P_QUANT, quant(xb, dim, &m, &e));
        matvec(&L->w1, hid, dim, x8, m, e, h1);
        matvec(&L->w3, hid, dim, x8, m, e, h3);
        PROF(P_SILU, op_silu_mul(h1, h3, hid, g));
        PROF(P_QUANT, quant(g, hid, &m, &e));
        matvec(&L->w2, dim, hid, x8, m, e, xb);
        PROF(P_ADD, op_add(x, xb, dim, x));
    }
}

// x to logits
static void classify(void) {
    const int dim = H->dim;
    int32_t m, e;
    PROF(P_NORM, op_rmsnorm(x, AT(const int32_t *, H->rms_final), dim, xb));
    PROF(P_QUANT, quant(xb, dim, &m, &e));
    llm_matrix_t emb = {H->emb_w, H->emb_m, H->emb_e};
    matvec(&emb, H->vocab, dim, x8, m, e, logits);
}

static void vsync(void) {}              // the CPU already waited for every result

static int argmax_logits(void) {
    int next;
    PROF(P_ARGMAX, next = op_argmax(logits, H->vocab));
    return next;
}
#endif

// ---------------------------------------------------------------------------
static void puts_(const char *t) { while (*t) llm_putc(*t++); }

static void putu(uint32_t v) {
    char b[11];
    int n = 0;
    do { b[n++] = (char)('0' + v % 10); v /= 10; } while (v);
    while (n) llm_putc(b[--n]);
}

static void puthex(uint32_t v) {
    for (int i = 7; i >= 0; i--) llm_putc("0123456789abcdef"[(v >> (4 * i)) & 15]);
}

static uint8_t *carve(uint8_t **at, uint32_t bytes) {
    uint8_t *r = *at;
    *at += A64(bytes);
    return r;
}

#ifndef LLM_NPU
static int32_t x_[MAX_DIM], xb_[MAX_DIM], q_[MAX_DIM], k_[MAX_DIM], v_[MAX_DIM], att_[MAX_DIM];
static int32_t h1_[MAX_HIDDEN], h3_[MAX_HIDDEN], g_[MAX_HIDDEN];
static int32_t s_[MAX_SEQ], p_[MAX_SEQ], pv_[MAX_SEQ];
static int8_t  x8_[MAX_HIDDEN], q8_[MAX_HEADS * A64(MAX_DIM / MAX_HEADS)], p8_[MAX_SEQ];
#endif

void llm_run(void) {
    H = (const llm_header_t *)llm_image;
    const uint32_t L = H->n_layers, S = H->seq_len, D_ = H->dim, NH = H->n_heads, HS = D_ / NH;
    if (H->magic != LLM_MAGIC || D_ > MAX_DIM || H->hidden > MAX_HIDDEN || S > MAX_SEQ ||
        NH > MAX_HEADS || HS % 16 || S % 64) {
        puts_("bad image\n");
        return;
    }
    ops_consts_t c = {H->log2e, H->inv127_m, H->inv127_e, H->rms_eps, (int)H->exp2_bits,
                      (int)H->sig_range, (int)H->sig_step_bits,
                      AT(const uint32_t *, H->exp2_lut), AT(const uint32_t *, H->sig_lut)};
    ops_init(&c);

    uint8_t *at = llm_scratch;
    K      = (int8_t *)carve(&at, L * NH * S * A64(HS));
    VT     = (int8_t *)carve(&at, L * D_ * S);
    k_m    = (int32_t *)carve(&at, 4 * L * S * NH);
    k_e    = (int32_t *)carve(&at, 4 * L * S * NH);
    v_m    = (int32_t *)carve(&at, 4 * L * S * NH);
    v_e    = (int32_t *)carve(&at, 4 * L * S * NH);
    logits = (int32_t *)carve(&at, 4 * H->vocab);
#ifdef LLM_NPU
    uint32_t vec = 4 * H->hidden;
    if (vec < 4 * D_) vec = 4 * D_;
    if (vec < 4 * S) vec = 4 * S;
    if (vec < NH * A64(HS)) vec = NH * A64(HS);
    int32_t **v32[] = {&x, &xb, &q, &k, &v, &att, &h1, &h3, &g, &s, &p, &pv};
    for (unsigned i = 0; i < sizeof v32 / sizeof v32[0]; i++) *v32[i] = (int32_t *)carve(&at, vec);
    x8 = (int8_t *)carve(&at, vec);
    q8 = (int8_t *)carve(&at, vec);
    p8 = (int8_t *)carve(&at, vec);
#ifdef LLM_VPU
    sc  = (int32_t *)carve(&at, 64);
    qsm = (int32_t *)carve(&at, 4 * MAX_HEADS);
    qse = (int32_t *)carve(&at, 4 * MAX_HEADS);
#else
    vsc = (int32_t *)carve(&at, 64);
#endif
#else
    x = x_;  xb = xb_;  q = q_;  k = k_;  v = v_;  att = att_;
    h1 = h1_;  h3 = h3_;  g = g_;  s = s_;  p = p_;  pv = pv_;
    x8 = x8_;  q8 = q8_;  p8 = p8_;
#endif
    if ((uint32_t)(at - llm_scratch) > H->scratch_bytes) {
        puts_("scratch too small\n");
        return;
    }

    const int32_t *prompt = AT(const int32_t *, H->prompt);
    int token = prompt[0];
    puts_("T ");
    putu((uint32_t)token);
    uint32_t steps = H->steps < S ? H->steps : S;
    for (uint32_t pos = 0; pos < steps; pos++) {
        llm_mark(pos);
        forward(token, (int)pos);
        const int known = pos + 1 < H->n_prompt;   // the prompt gives the next token
        int next = known ? prompt[pos + 1] : 0;
        if (!known || (H->flags & LLM_ALL_LOGITS)) {
            classify();
            int best = argmax_logits();  // VPU build: also makes the logits readable
            llm_mark(0x80000000u | pos); // the hash is a check, not the model: timed apart
            PROF(P_HASH, hash_logits(logits, H->vocab));
            if (!known) next = best;
        } else if (pos + 2 == H->n_prompt) {
            vsync();                     // prefill ends here: time it to its last result
        }
        if (next == BOS) break;
        llm_putc(',');
        putu((uint32_t)next);
        token = next;
    }
    llm_mark(0xFFFFFFFFu);
    puts_("\nH ");
    puthex(hash);
    llm_putc('\n');
#ifdef LLM_PROF
    for (int i = 0; i < P_N; i++) {
        puts_("P ");
        puts_(prof_name[i]);
        llm_putc(' ');
        putu((uint32_t)prof[i]);
        llm_putc('\n');
    }
#endif
}
