// model.c - the forward pass and greedy generation, in the same order as
// ref/fixed_model.py and ref/run.py (generate).
//
// Scratch area after the image (shared range, uncached), laid out so every
// NPU operand is 64-byte aligned (HSP: a head's K row padded to 64 bytes):
//
//   K    [layer][kv head][pos][HSP] int8, rows for the score matvec
//   V^T  [layer][kv dim][seq]       int8, rows for the weighted-sum matvec
//   k_m, k_e, v_m, v_e [layer][kv head][pos]   int32 scale pairs
//   logits [token][vocab]           int32, a row per token of a batch (NB)
//   vectors (LLM_NPU only)          everything the NPU reads or writes
//
// Built with LLM_NPU, the matvecs run on the NPU (rtl/npu.sv). The CPU reads
// an NPU result after soc_wait() (it ends with a fence), and fences before a
// matvec that reads what it wrote (sw/common/soc.h). Without LLM_NPU the small vectors are
// in .bss (cached) and op_matvec does the work: the CPU-only baseline. With
// LLM_VPU as well, the element-wise ops run on the VPU too, and the prompt goes
// NB tokens at a time: they share the matrices, so one MATMUL does NB matvecs.
// With a draft table in the image, generation does the same: guessed tokens
// (draft.c) go through with the known one, and count up to the first wrong guess.

#include "llm.h"
#include "ops.h"
#ifdef LLM_VPU
#include "draft.h"
#endif

// The NPU + VPU build and the native one also run the chat model: heads that
// share K and V, and FFN vectors over the units' 1024 elements, in up to 4 blocks
#if defined(LLM_VPU) || !defined(__riscv)
#define CHAT 1
#define MAX_DIM    960
#define MAX_HIDDEN 2560
#define MAX_SEQ    512
#define MAX_HEADS  16
#else
#define CHAT 0
#define MAX_DIM    288
#define MAX_HIDDEN 768
#define MAX_SEQ    256
#define MAX_HEADS  8
#endif
#define BOS        1
#define VEC        (4 * MAX_HIDDEN)    // bytes per vector in the scratch area; token t's copy: t * VEC further

static const llm_header_t *H;

static int32_t *x, *xb, *q, *k, *v, *att, *h1, *h3, *g, *s, *p, *pv, *logits;
static int8_t  *x8, *q8, *p8;

static int8_t  *K, *VT;
static int32_t *k_m, *k_e, *v_m, *v_e;

#define AT(type, off) ((type)(llm_image + (off)))

static inline int kv_heads(void) { return (int)(CHAT ? H->n_kv_heads : H->n_heads); }
static inline int blocks(void) { return CHAT ? (int)H->ffn_blocks : 1; }
static inline int kv_head(int h) { return CHAT ? h * (int)H->n_kv_heads / (int)H->n_heads : h; }
static inline int stops(int32_t token) {
    return CHAT ? (uint32_t)token < 32 && (H->stop >> token & 1) : token == BOS;
}
// Layer l's W2, block b
static inline const llm_matrix_t *w2_block(const llm_layer_t *L, int l, int b) {
    return b ? AT(const llm_matrix_t *, H->w2b) + l * (blocks() - 1) + b - 1 : &L->w2;
}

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
// issued before it, and each VPU command for every NPU command but the last
// npu_ahead, whose results it doesn't use: those may still run. Matvecs read
// their vector scale where the VPU's quantize wrote it, so the CPU waits only
// for the token.
static uint32_t vpu_n;                  // VPU commands issued
static uint32_t npu_ahead;
typedef const int32_t *vs_t;            // vector scale: where it is

// A layer's code must fit the 4 KiB direct-mapped I-cache, or the units wait for
// commands: helpers stay out of line, forward is one function built for size
#define NOINLINE __attribute__((noinline))
#define SMALL    __attribute__((noinline, optimize("Os")))
#define NB NPU_BANKS                    // tokens per batch
static int bn;                          // tokens in this batch

// One matrix times each token's vector (scales vm[t], ve[t])
NOINLINE static void mv(const int8_t *w, int ws, int rows, int cols, const int8_t *in,
               const int32_t *rm, const int32_t *re, int ss, vs_t vm, vs_t ve, int32_t *out) {
    if (bn == 1)
        soc_matvec(w, (uint32_t)ws, (uint32_t)rows, (uint32_t)cols, in, rm, re, (uint32_t)ss,
                   vm, ve, out, UNIT_VPU, vpu_n);
    else
        soc_matmul(w, (uint32_t)ws, (uint32_t)rows, (uint32_t)cols, in, VEC, (uint32_t)bn, rm, re,
                   (uint32_t)ss, vm, ve, out, VEC, UNIT_VPU, vpu_n);
    npu_n++;
}

NOINLINE static void vcmd(uint32_t op, const uint32_t *arg, uint32_t nargs) {
    soc_cmd(UNIT_VPU, op, UNIT_NPU, npu_n - npu_ahead, arg, nargs);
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
#ifndef NB
#define NB 1
#define NOINLINE
#endif

NOINLINE static void matvec(const llm_matrix_t *mat, int rows, int cols, const int8_t *in,
                   vs_t vm, vs_t ve, int32_t *out) {
    mv(AT(const int8_t *, mat->w), (int)A64(cols), rows, cols, in, AT(const int32_t *, mat->m),
       AT(const int32_t *, mat->e), 1, vm, ve, out);
}


#define LOGITS(t) (logits + (t) * (A64(4 * H->vocab) / 4))    // t is 0 without the VPU

static uint32_t hash = 0x811C9DC5u;

static void hash_logits(const int32_t *l, int n) {
#ifdef LLM_DEMO                         // make demo, chat: no check, 5x fewer cycles to simulate
    n = 0;
#endif
    for (int i = 0; i < n; i++) {
        uint32_t w = (uint32_t)l[i];
        for (int b = 0; b < 4; b++) hash = (hash ^ ((w >> (8 * b)) & 0xFF)) * 0x01000193u;
    }
}

#ifdef LLM_VPU
// Values the VPU writes: scales per token (m and e apart, as the NPU reads
// them), and the token for the CPU
static int32_t *x8m, *x8e;              // [NB]        x8's scale
static int32_t *p8m, *p8e;              // [2][NB]     p8's, per copy (HALF)
static int32_t *qsm, *qse;              // [head][NB]  q's, per head
static int32_t *best;

#define P SOC_PTR

NOINLINE static void vquant(const int32_t *in, int n, int group, const void *q, int es, int gs,
                   const int32_t *sm, const int32_t *se, int sgs) {
    uint32_t a[] = {P(in), (uint32_t)n, (uint32_t)group, P(q), (uint32_t)es, (uint32_t)gs, P(sm), P(se),
                    (uint32_t)sgs, (uint32_t)H->inv127_m, (uint32_t)H->inv127_e};
    vcmd(VOP_QUANTIZE, a, 11);
}

// Token t's x8; the next matmuls read its scale
static void quant_x8(const int32_t *in, int n, int t) {
    vquant(in, n, n, x8 + t * VEC, 1, 0, x8m + t, x8e + t, 0);
}

NOINLINE static void vrmsnorm(const int32_t *in, uint32_t w, int n, int32_t *out) {
    uint32_t a[] = {P(in), P(AT(const int32_t *, w)), (uint32_t)n, P(out), (uint32_t)H->rms_eps};
    vcmd(VOP_RMSNORM, a, 5);
}

NOINLINE static void v2(uint32_t op, const int32_t *in0, const int32_t *in1, int n, int32_t *out) {
    uint32_t a[] = {P(in0), P(in1), (uint32_t)n, P(out)};
    if (op == VOP_SILU) {
        uint32_t b[] = {P(in0), P(in1), (uint32_t)n, P(out), P(AT(const uint32_t *, H->sig_lut)),
                        H->sig_range, H->sig_step_bits};
        vcmd(op, b, 7);
    } else vcmd(op, a, 4);
}

// Token t's copy of an int32 vector
#define V(p, t) ((p) + (t) * (VEC / 4))
#define EACH(t) for (int t = 0; t < n; t++)
// s and p8 have two copies, for even and odd heads, in the halves of a vector's
// VEC bytes: MAX_SEQ words fit in one
#define HALF (VEC / 2)
_Static_assert(4 * MAX_SEQ <= HALF && HALF % 64 == 0, "two score vectors per VEC");

// n tokens (at most NB) at positions pos, pos + 1, ... Each layer finishes for
// all of them before the next: the K and V rows of the whole batch are in the
// cache before any token's attention, which reads only its own past.
SMALL static void forward(const int32_t *token, int pos, int n) {
    const int dim = H->dim, hid = H->hidden, nh = H->n_heads, hs = dim / nh, seq = H->seq_len;
    const int nkv = kv_heads(), kvd = nkv * hs, nb = blocks(), bh = hid / nb;
    const int hsp = (int)A64(hs);
    const llm_layer_t *layers = AT(const llm_layer_t *, H->layers);
    bn = n;

    EACH(t) {
        uint32_t a[] = {P(AT(const int8_t *, H->emb_w) + token[t] * A64(dim)), (uint32_t)dim,
                        (uint32_t)AT(const int32_t *, H->emb_m)[token[t]],
                        (uint32_t)AT(const int32_t *, H->emb_e)[token[t]], P(V(x, t))};
        vcmd(VOP_DEQUANT, a, 5);
    }

    for (int l = 0; l < (int)H->n_layers; l++) {
        const llm_layer_t *L = &layers[l];
        int8_t  *Kl = K + l * nkv * seq * hsp, *VTl = VT + l * kvd * seq;
        int32_t *kml = k_m + l * nkv * seq, *kel = k_e + l * nkv * seq;
        int32_t *vml = v_m + l * nkv * seq, *vel = v_e + l * nkv * seq;

        EACH(t) {
            vrmsnorm(V(x, t), L->rms_att, dim, V(xb, t));
            quant_x8(V(xb, t), dim, t);
        }
        matvec(&L->wq, dim, dim, x8, x8m, x8e, q);
        matvec(&L->wk, kvd, dim, x8, x8m, x8e, k);
        matvec(&L->wv, kvd, dim, x8, x8m, x8e, v);
        EACH(t) {
            const int pt = pos + t;
            const int32_t *cos = AT(const int32_t *, H->rope_cos) + pt * (hs / 2);
            const int32_t *sin = AT(const int32_t *, H->rope_sin) + pt * (hs / 2);
            for (int i = 0; i < 2; i++) {
                npu_ahead = 2 - i;           // q needs only Wq done, k also Wk
                int32_t *u = V(i ? k : q, t);
                uint32_t a[] = {P(u), P(cos), P(sin), (uint32_t)(i ? kvd : dim), (uint32_t)hs, P(u)};
                vcmd(VOP_ROPE, a, 6);
            }
            // Per head: K rows, V^T columns (strided bytes), q (its scales per head)
            vquant(V(k, t), kvd, hs, Kl + pt * hsp, 1, seq * hsp, kml + pt, kel + pt, 4 * seq);
            vquant(V(q, t), dim, hs, q8 + t * VEC, 1, hsp, qsm + t, qse + t, 4 * NB);
            npu_ahead = 0;
            vquant(V(v, t), kvd, hs, VTl + pt, seq, hs * seq, vml + pt, vel + pt, 4 * seq);
        }

        // Matvecs run to the batch's last position. Token t uses its first
        // pos + t + 1 scores; past those its p8 is zero (llm_run clears it,
        // and a slot's length only grows), so later tokens' V count nothing.
        // The NPU scores head h + 1 while the VPU works on head h's scores.
        const int len = pos + n;
        for (int i = 0; i <= nh; i++) {
            if (i < nh) {
                const int kh = kv_head(i);
                mv(Kl + kh * seq * hsp, hsp, len, hs, q8 + i * hsp, kml + kh * seq, kel + kh * seq, 1,
                   qsm + i * NB, qse + i * NB, s + (i & 1) * (HALF / 4));
            }
            const int h = i - 1;
            if (h < 0) continue;
            const int kh = kv_head(h);
            int32_t *sh = s + (h & 1) * (HALF / 4), *pm = p8m + (h & 1) * NB, *pe = p8e + (h & 1) * NB;
            int8_t *ph = p8 + (h & 1) * HALF;
            npu_ahead = i < nh;
            EACH(t) {
                const int m = pos + t + 1;
                {
                    uint32_t a[] = {P(V(sh, t)), (uint32_t)m, P(p), P(AT(const uint32_t *, H->exp2_lut)),
                                    (uint32_t)H->log2e, H->exp2_bits};
                    vcmd(VOP_SOFTMAX, a, 6);
                }
                {
                    uint32_t a[] = {P(p), P(vml + kh * seq), P(vel + kh * seq), (uint32_t)m,
                                    (uint32_t)H->p_frac, P(pv)};
                    vcmd(VOP_MULSC, a, 6);
                }
                vquant(pv, m, m, ph + t * VEC, 1, 0, pm + t, pe + t, 0);
            }
            npu_ahead = 0;
            mv(VTl + kh * hs * seq, seq, hs, len, ph, &H->p_row_m, &H->p_row_e, 0,
               pm, pe, att + h * hs);
        }

        EACH(t) quant_x8(V(att, t), dim, t);
        matvec(&L->wo, dim, dim, x8, x8m, x8e, xb);
        EACH(t) {
            v2(VOP_ADD, V(x, t), V(xb, t), dim, V(x, t));
            vrmsnorm(V(x, t), L->rms_ffn, dim, V(xb, t));
            quant_x8(V(xb, t), dim, t);
        }
        matvec(&L->w1, hid, dim, x8, x8m, x8e, h1);
        matvec(&L->w3, hid, dim, x8, x8m, x8e, h3);
        for (int b = 0; b < nb; b++) {
            EACH(t) {
                v2(VOP_SILU, V(h1, t) + b * bh, V(h3, t) + b * bh, bh, g);
                quant_x8(g, bh, t);
            }
            matvec(w2_block(L, l, b), dim, bh, x8, x8m, x8e, xb);
            EACH(t) v2(VOP_ADD, V(x, t), V(xb, t), dim, V(x, t));
        }
    }
}

// The batch's x to logits: one pass over the embedding for all n tokens
static void classify(int n) {
    const int dim = H->dim;
    EACH(t) {
        vrmsnorm(V(x, t), H->rms_final, dim, V(xb, t));
        quant_x8(V(xb, t), dim, t);
    }
    soc_matmul(AT(const int8_t *, H->emb_w), A64(dim), H->vocab, (uint32_t)dim, x8, VEC, (uint32_t)n,
               AT(const int32_t *, H->emb_m), AT(const int32_t *, H->emb_e), 1, x8m, x8e,
               logits, A64(4 * H->vocab), UNIT_VPU, vpu_n);
    npu_n++;
}

// The token after each of the batch's n, by the VPU, all at once with token 0;
// after it, the logits are readable
static int argmax_logits(int t, int n) {
    if (!t) {
        EACH(i) {
            uint32_t a[] = {P(LOGITS(i)), H->vocab, P(best + i)};
            vcmd(VOP_ARGMAX, a, 3);
        }
        vsync();
    }
    return best[t];
}
#else
static int32_t qs_m[MAX_HEADS], qs_e[MAX_HEADS];

static void quant(const int32_t *in, int n, int32_t *m, int32_t *e) {
    op_quantize(in, n, n, x8, 1, m, e);
}

static void forward(const int32_t *tokens, int pos, int n) {
    const int dim = H->dim, hid = H->hidden, nh = H->n_heads, hs = dim / nh, seq = H->seq_len;
    const int nkv = CHAT ? kv_heads() : nh, kvd = CHAT ? nkv * hs : dim, nb = blocks(), bh = CHAT ? hid / nb : hid;
    const int hsp = (int)A64(hs);
    const llm_layer_t *layers = AT(const llm_layer_t *, H->layers);
    const int32_t *cos = AT(const int32_t *, H->rope_cos) + pos * (hs / 2);
    const int32_t *sin = AT(const int32_t *, H->rope_sin) + pos * (hs / 2);
    const int token = tokens[0];
    int32_t m, e;
    (void)n;                            // always 1

    PROF(P_DEQUANT, op_dequant(AT(const int8_t *, H->emb_w) + token * A64(dim), dim,
               AT(const int32_t *, H->emb_m)[token], AT(const int32_t *, H->emb_e)[token], x));

    for (int l = 0; l < (int)H->n_layers; l++) {
        const llm_layer_t *L = &layers[l];
        int8_t  *Kl = K + l * nkv * seq * hsp, *VTl = VT + l * kvd * seq;
        int32_t *kml = k_m + l * nkv * seq, *kel = k_e + l * nkv * seq;
        int32_t *vml = v_m + l * nkv * seq, *vel = v_e + l * nkv * seq;

        PROF(P_NORM, op_rmsnorm(x, AT(const int32_t *, L->rms_att), dim, xb));
        PROF(P_QUANT, quant(xb, dim, &m, &e));
        matvec(&L->wq, dim, dim, x8, m, e, q);
        matvec(&L->wk, kvd, dim, x8, m, e, k);
        matvec(&L->wv, kvd, dim, x8, m, e, v);
        PROF(P_ROPE, op_rope(q, cos, sin, dim, hs));
        PROF(P_ROPE, op_rope(k, cos, sin, kvd, hs));

        // Per head (quantizing each head alone is the same as groups of hs)
        for (int h = 0; h < nh; h++) {
          if (h < nkv) {
            PROF(P_QUANT, op_quantize(k + h * hs, hs, hs, Kl + (h * seq + pos) * hsp, 1,
                        kml + h * seq + pos, kel + h * seq + pos));
            PROF(P_QUANT, op_quantize(v + h * hs, hs, hs, VTl + h * hs * seq + pos, seq,
                        vml + h * seq + pos, vel + h * seq + pos));
          }
            PROF(P_QUANT, op_quantize(q + h * hs, hs, hs, q8 + h * hsp, 1, qs_m + h, qs_e + h));
        }
        for (int h = 0; h < nh; h++) {
            const int kh = kv_head(h);
            mv(Kl + kh * seq * hsp, hsp, pos + 1, hs, q8 + h * hsp, kml + kh * seq, kel + kh * seq, 1,
               qs_m[h], qs_e[h], s);
            PROF(P_SOFTMAX, op_softmax(s, pos + 1, p));
            PROF(P_SCALES, op_mul_scales(p, vml + kh * seq, vel + kh * seq, 1, pos + 1, H->p_frac, pv));
            PROF(P_QUANT, op_quantize(pv, pos + 1, pos + 1, p8, 1, &m, &e));
            mv(VTl + kh * hs * seq, seq, hs, pos + 1, p8, &H->p_row_m, &H->p_row_e, 0,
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
        for (int b = 0; b < nb; b++) {
            PROF(P_QUANT, quant(g + b * bh, bh, &m, &e));
            matvec(w2_block(L, l, b), dim, bh, x8, m, e, xb);
            PROF(P_ADD, op_add(x, xb, dim, x));
        }
    }
}

// x to logits
static void classify(int n) {
    const int dim = H->dim;
    int32_t m, e;
    (void)n;
    PROF(P_NORM, op_rmsnorm(x, AT(const int32_t *, H->rms_final), dim, xb));
    PROF(P_QUANT, quant(xb, dim, &m, &e));
    llm_matrix_t emb = {H->emb_w, H->emb_m, H->emb_e};
    matvec(&emb, H->vocab, dim, x8, m, e, logits);
}

static void vsync(void) {}              // the CPU already waited for every result

static int argmax_logits(int t, int n) {
    int next;
    (void)t;
    (void)n;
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

#ifdef LLM_DEMO
// make chat: ask the host for the next message and wait for it. It appends the
// tokens to the prompt, sets n_prompt and steps, then raises turn (the
// testbench does this, tb/soc_tb.sv). n_prompt 0 ends the run.
static int next_turn(void) {
    static uint32_t seen;
    if (!(H->flags & LLM_CHAT)) return 0;
    llm_mark(LLM_NEXT_TURN);
    while (((const volatile llm_header_t *)H)->turn == seen) {}
    seen++;
    soc_fence();
    return H->n_prompt != 0;
}
#else
#define next_turn() 0
#endif

#ifndef LLM_NPU
static int32_t x_[MAX_DIM], xb_[MAX_DIM], q_[MAX_DIM], k_[MAX_DIM], v_[MAX_DIM], att_[MAX_DIM];
static int32_t h1_[MAX_HIDDEN], h3_[MAX_HIDDEN], g_[MAX_HIDDEN];
static int32_t s_[MAX_SEQ], p_[MAX_SEQ], pv_[MAX_SEQ];
static int8_t  x8_[MAX_HIDDEN], q8_[MAX_HEADS * A64(MAX_DIM / MAX_HEADS)], p8_[MAX_SEQ];
#endif

void llm_run(void) {
    H = (const llm_header_t *)llm_image;
    const uint32_t L = H->n_layers, S = H->seq_len, D_ = H->dim, NH = H->n_heads, HS = D_ / NH;
    const uint32_t NK = CHAT ? H->n_kv_heads : NH, KD = CHAT ? NK * HS : D_;
    if (H->magic != LLM_MAGIC || D_ > MAX_DIM || H->hidden > MAX_HIDDEN || S > MAX_SEQ ||
        NH > MAX_HEADS || NH * A64(HS) > VEC || HS % 16 || S % 64 ||
        (CHAT && (H->ffn_blocks < 1 || H->ffn_blocks > 4 || !NK || NK > NH))) {
        puts_("bad image\n");
        return;
    }
    ops_consts_t c = {H->log2e, H->inv127_m, H->inv127_e, H->rms_eps, (int)H->exp2_bits,
                      (int)H->sig_range, (int)H->sig_step_bits,
                      AT(const uint32_t *, H->exp2_lut), AT(const uint32_t *, H->sig_lut)};
    ops_init(&c);

    uint8_t *at = llm_scratch;
    K      = (int8_t *)carve(&at, L * NK * S * A64(HS));
    VT     = (int8_t *)carve(&at, L * KD * S);
    k_m    = (int32_t *)carve(&at, 4 * L * S * NK);
    k_e    = (int32_t *)carve(&at, 4 * L * S * NK);
    v_m    = (int32_t *)carve(&at, 4 * L * S * NK);
    v_e    = (int32_t *)carve(&at, 4 * L * S * NK);
    logits = (int32_t *)carve(&at, NB * A64(4 * H->vocab));
#ifdef LLM_NPU
    int32_t **v32[] = {&x, &xb, &q, &k, &v, &att, &h1, &h3, &g, &s, &p, &pv};
    for (unsigned i = 0; i < sizeof v32 / sizeof v32[0]; i++) *v32[i] = (int32_t *)carve(&at, NB * VEC);
    x8 = (int8_t *)carve(&at, NB * VEC);
    q8 = (int8_t *)carve(&at, NB * VEC);
    p8 = (int8_t *)carve(&at, NB * VEC);
#ifdef LLM_VPU
    int32_t **sc[] = {&x8m, &x8e, &p8m, &p8e, &best};
    for (unsigned i = 0; i < sizeof sc / sizeof sc[0]; i++) *sc[i] = (int32_t *)carve(&at, 2 * 4 * NB);
    qsm = (int32_t *)carve(&at, 4 * MAX_HEADS * NB);
    qse = (int32_t *)carve(&at, 4 * MAX_HEADS * NB);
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

#ifdef LLM_VPU
    for (uint32_t i = 0; i < NB * VEC / 4; i++) ((volatile int32_t *)p8)[i] = 0;   // see forward
    soc_fence();
#endif

#ifdef LLM_DEMO
    if ((H->flags & LLM_CHAT) && !next_turn()) return;
#endif
    const int32_t *prompt = AT(const int32_t *, H->prompt);
    int32_t token = prompt[0];
    puts_("T ");
    putu((uint32_t)token);
    uint32_t pos = 0;
turn:;
    const uint32_t steps = H->steps < S ? H->steps : S;
    const uint32_t known = H->n_prompt - 1;      // positions whose next token the prompt gives
    while (pos < steps) {
        uint32_t n = 1;
        while (n < NB && pos + n < known && pos + n < steps) n++;
        llm_mark(pos);
        const int32_t *in = pos < known ? prompt + pos : &token;
#if NB > 1
        static uint16_t text[MAX_SEQ + NB];      // every token so far, then guesses
        static int32_t guess[NB];
        if (pos < known) {
            for (uint32_t t = 0; t < n; t++) text[pos + t] = (uint16_t)in[t];
        } else if (H->draft) {
            const uint32_t room = steps - pos - 1;
            text[pos] = (uint16_t)token;
            n += (uint32_t)draft_guess(text, (int)pos + 1, AT(const uint32_t *, H->draft), H->draft_bits,
                                       H->draft_threshold, room < DRAFT_MAX ? (int)room : DRAFT_MAX);
            for (uint32_t t = 0; t < n; t++) guess[t] = text[pos + t];
            in = guess;
        }
#endif
        forward(in, (int)pos, (int)n);
        for (uint32_t t = 0; t < n; t++, pos++) {
            if (pos < known) token = prompt[pos + 1];
            if (pos >= known || (H->flags & LLM_ALL_LOGITS)) {
                if (!t) classify((int)n);        // the whole batch
                int best_t = argmax_logits((int)t, (int)n);    // VPU build: also makes the logits readable
                if (!t) llm_mark(0x80000000u | pos);     // the hash is a check, not the model: timed apart
                PROF(P_HASH, hash_logits(LOGITS(t), H->vocab));
                if (pos >= known) token = best_t;
            } else if (pos + 1 == known) {
                vsync();                         // prefill ends here: time it to its last result
            }
            if ((!CHAT || pos >= known) && stops(token)) {
                pos++;
                goto end;
            }
            llm_putc(',');
            putu((uint32_t)token);
#if NB > 1
            if (pos >= known && t + 1 < n && token != in[t + 1]) {
                pos++;                           // a wrong guess: what follows it doesn't count, and
                break;                           // the next pass overwrites its K and V
            }
#endif
        }
    }
end:
    if (next_turn()) goto turn;                  // the KV cache holds the first pos tokens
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
