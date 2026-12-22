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
// an NPU result only through D(p): its address depends on the DONE count
// the wait returned (sw/common/soc.h). Without LLM_NPU the small vectors are
// in .bss (cached) and op_matvec does the work: the CPU-only baseline.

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
static int32_t qs_m[MAX_HEADS], qs_e[MAX_HEADS];

static int8_t  *K, *VT;
static int32_t *k_m, *k_e, *v_m, *v_e;

#define AT(type, off) ((type)(llm_image + (off)))

#ifdef LLM_NPU
#include "soc.h"

static uint32_t z;                      // zero, dependent on the last DONE read
static uint32_t npu_n;                  // NPU commands issued
#define D(ptr) soc_after(ptr, z)

static void mv(const int8_t *w, int ws, int rows, int cols, const int8_t *in,
               const int32_t *rm, const int32_t *re, int ss, int32_t vm, int32_t ve, int32_t *out) {
    soc_matvec(w, (uint32_t)ws, (uint32_t)rows, (uint32_t)cols, in, rm, re, (uint32_t)ss, vm, ve, out, 0, 0);
    z = soc_wait(UNIT_NPU, ++npu_n);
}
#else
#define D(ptr) (ptr)
#define mv op_matvec
#endif

static void matvec(const llm_matrix_t *mat, int rows, int cols, const int8_t *in,
                   int32_t vm, int32_t ve, int32_t *out) {
    mv(AT(const int8_t *, mat->w), (int)A64(cols), rows, cols, in, AT(const int32_t *, mat->m),
       AT(const int32_t *, mat->e), 1, vm, ve, out);
}

static void quant(const int32_t *in, int n, int32_t *m, int32_t *e) {
    op_quantize(in, n, n, x8, 1, m, e);
}

static uint32_t hash = 0x811C9DC5u;

static void hash_logits(const int32_t *l, int n) {
    for (int i = 0; i < n; i++) {
        uint32_t w = (uint32_t)l[i];
        for (int b = 0; b < 4; b++) hash = (hash ^ ((w >> (8 * b)) & 0xFF)) * 0x01000193u;
    }
}

static void forward(int token, int pos) {
    const int dim = H->dim, hid = H->hidden, nh = H->n_heads, hs = dim / nh, seq = H->seq_len;
    const int hsp = (int)A64(hs);
    const llm_layer_t *layers = AT(const llm_layer_t *, H->layers);
    const int32_t *cos = AT(const int32_t *, H->rope_cos) + pos * (hs / 2);
    const int32_t *sin = AT(const int32_t *, H->rope_sin) + pos * (hs / 2);
    int32_t m, e;

    op_dequant(AT(const int8_t *, H->emb_w) + token * A64(dim), dim,
               AT(const int32_t *, H->emb_m)[token], AT(const int32_t *, H->emb_e)[token], x);

    for (int l = 0; l < (int)H->n_layers; l++) {
        const llm_layer_t *L = &layers[l];
        int8_t  *Kl = K + l * nh * seq * hsp, *VTl = VT + l * dim * seq;
        int32_t *kml = k_m + l * nh * seq, *kel = k_e + l * nh * seq;
        int32_t *vml = v_m + l * nh * seq, *vel = v_e + l * nh * seq;

        op_rmsnorm(x, AT(const int32_t *, L->rms_att), dim, xb);
        quant(xb, dim, &m, &e);
        matvec(&L->wq, dim, dim, x8, m, e, q);
        matvec(&L->wk, dim, dim, x8, m, e, k);
        matvec(&L->wv, dim, dim, x8, m, e, v);
        op_rope(D(q), cos, sin, dim, hs);
        op_rope(D(k), cos, sin, dim, hs);

        // Per head (quantizing each head alone is the same as groups of hs)
        for (int h = 0; h < nh; h++) {
            op_quantize(D(k) + h * hs, hs, hs, Kl + (h * seq + pos) * hsp, 1,
                        kml + h * seq + pos, kel + h * seq + pos);
            op_quantize(D(v) + h * hs, hs, hs, VTl + h * hs * seq + pos, seq,
                        vml + h * seq + pos, vel + h * seq + pos);
            op_quantize(D(q) + h * hs, hs, hs, q8 + h * hsp, 1, qs_m + h, qs_e + h);
        }
        for (int h = 0; h < nh; h++) {
            mv(Kl + h * seq * hsp, hsp, pos + 1, hs, q8 + h * hsp, kml + h * seq, kel + h * seq, 1,
               qs_m[h], qs_e[h], s);
            op_softmax(D(s), pos + 1, p);
            op_mul_scales(p, vml + h * seq, vel + h * seq, 1, pos + 1, H->p_frac, pv);
            op_quantize(pv, pos + 1, pos + 1, p8, 1, &m, &e);
            mv(VTl + h * hs * seq, seq, hs, pos + 1, p8, &H->p_row_m, &H->p_row_e, 0,
               m, e, att + h * hs);
        }

        quant(D(att), dim, &m, &e);
        matvec(&L->wo, dim, dim, x8, m, e, xb);
        op_add(x, D(xb), dim, x);

        op_rmsnorm(x, AT(const int32_t *, L->rms_ffn), dim, xb);
        quant(xb, dim, &m, &e);
        matvec(&L->w1, hid, dim, x8, m, e, h1);
        matvec(&L->w3, hid, dim, x8, m, e, h3);
        op_silu_mul(D(h1), D(h3), hid, g);
        quant(g, hid, &m, &e);
        matvec(&L->w2, dim, hid, x8, m, e, xb);
        op_add(x, D(xb), dim, x);
    }

    op_rmsnorm(x, AT(const int32_t *, H->rms_final), dim, xb);
    quant(xb, dim, &m, &e);
    llm_matrix_t emb = {H->emb_w, H->emb_m, H->emb_e};
    matvec(&emb, H->vocab, dim, x8, m, e, logits);
}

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
        hash_logits(D(logits), H->vocab);
        int next = pos + 1 < H->n_prompt ? prompt[pos + 1] : op_argmax(D(logits), H->vocab);
        if (next == BOS) break;
        llm_putc(',');
        putu((uint32_t)next);
        token = next;
    }
    llm_mark(0xFFFFFFFFu);
    puts_("\nH ");
    puthex(hash);
    llm_putc('\n');
}
