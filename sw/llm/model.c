// model.c - the forward pass and greedy generation, in the same order as
// ref/fixed_model.py and ref/run.py (generate). Small vectors live in .bss
// (cached); the KV cache and logits in the scratch area after the image
// (shared range, uncached), laid out as the NPU will read them:
//
//   K    [layer][pos][dim]          int8, rows for the score matvec
//   V^T  [layer][dim][seq]          int8, rows for the weighted-sum matvec
//   k_m, k_e, v_m, v_e [layer][pos][head]   int32 scale pairs
//   logits [vocab]                  int32

#include "llm.h"
#include "ops.h"

#define MAX_DIM    288
#define MAX_HIDDEN 768
#define MAX_SEQ    256
#define MAX_HEADS  8
#define BOS        1

static const llm_header_t *H;

static int32_t x[MAX_DIM], xb[MAX_DIM], q[MAX_DIM], k[MAX_DIM], v[MAX_DIM], att[MAX_DIM];
static int32_t h1[MAX_HIDDEN], h3[MAX_HIDDEN], g[MAX_HIDDEN];
static int32_t s[MAX_SEQ], p[MAX_SEQ], pv[MAX_SEQ];
static int8_t  x8[MAX_HIDDEN], q8[MAX_DIM], p8[MAX_SEQ];
static int32_t qs_m[MAX_HEADS], qs_e[MAX_HEADS];

static int8_t  *K, *VT;
static int32_t *k_m, *k_e, *v_m, *v_e, *logits;

#define AT(type, off) ((type)(llm_image + (off)))

static void matvec(const llm_matrix_t *mat, int rows, int cols, const int8_t *in,
                   int32_t vm, int32_t ve, int32_t *out) {
    op_matvec(AT(const int8_t *, mat->w), cols, rows, cols, in, AT(const int32_t *, mat->m),
              AT(const int32_t *, mat->e), 1, vm, ve, out);
}

static void quant(const int32_t *in, int n, int32_t *m, int32_t *e) {
    op_quantize(in, n, n, x8, 1, m, e);
}

static uint32_t hash = 0x811C9DC5u;

static void hash_logits(int n) {
    for (int i = 0; i < n; i++) {
        uint32_t w = (uint32_t)logits[i];
        for (int b = 0; b < 4; b++) hash = (hash ^ ((w >> (8 * b)) & 0xFF)) * 0x01000193u;
    }
}

static void forward(int token, int pos) {
    const int dim = H->dim, hid = H->hidden, nh = H->n_heads, hs = dim / nh, seq = H->seq_len;
    const llm_layer_t *layers = AT(const llm_layer_t *, H->layers);
    const int32_t *cos = AT(const int32_t *, H->rope_cos) + pos * (hs / 2);
    const int32_t *sin = AT(const int32_t *, H->rope_sin) + pos * (hs / 2);
    int32_t m, e;

    op_dequant(AT(const int8_t *, H->emb_w) + token * dim, dim,
               AT(const int32_t *, H->emb_m)[token], AT(const int32_t *, H->emb_e)[token], x);

    for (int l = 0; l < (int)H->n_layers; l++) {
        const llm_layer_t *L = &layers[l];
        int8_t  *Kl = K + l * seq * dim, *VTl = VT + l * dim * seq;
        int32_t *kml = k_m + l * seq * nh, *kel = k_e + l * seq * nh;
        int32_t *vml = v_m + l * seq * nh, *vel = v_e + l * seq * nh;

        op_rmsnorm(x, AT(const int32_t *, L->rms_att), dim, xb);
        quant(xb, dim, &m, &e);
        matvec(&L->wq, dim, dim, x8, m, e, q);
        op_rope(q, cos, sin, dim, hs);
        matvec(&L->wk, dim, dim, x8, m, e, k);
        op_rope(k, cos, sin, dim, hs);
        matvec(&L->wv, dim, dim, x8, m, e, v);

        op_quantize(k, dim, hs, Kl + pos * dim, 1, kml + pos * nh, kel + pos * nh);
        op_quantize(v, dim, hs, VTl + pos, seq, vml + pos * nh, vel + pos * nh);

        op_quantize(q, dim, hs, q8, 1, qs_m, qs_e);   // per head; same as quantizing each head alone
        for (int h = 0; h < nh; h++) {
            op_matvec(Kl + h * hs, dim, pos + 1, hs, q8 + h * hs, kml + h, kel + h, nh,
                      qs_m[h], qs_e[h], s);
            op_softmax(s, pos + 1, p);
            op_mul_scales(p, vml + h, vel + h, nh, pos + 1, H->p_frac, pv);
            op_quantize(pv, pos + 1, pos + 1, p8, 1, &m, &e);
            op_matvec(VTl + h * hs * seq, seq, hs, pos + 1, p8, &H->p_row_m, &H->p_row_e, 0,
                      m, e, att + h * hs);
        }

        quant(att, dim, &m, &e);
        matvec(&L->wo, dim, dim, x8, m, e, xb);
        op_add(x, xb, dim, x);

        op_rmsnorm(x, AT(const int32_t *, L->rms_ffn), dim, xb);
        quant(xb, dim, &m, &e);
        matvec(&L->w1, hid, dim, x8, m, e, h1);
        matvec(&L->w3, hid, dim, x8, m, e, h3);
        op_silu_mul(h1, h3, hid, g);
        quant(g, hid, &m, &e);
        matvec(&L->w2, dim, hid, x8, m, e, xb);
        op_add(x, xb, dim, x);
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
    *at += (bytes + 63) & ~63u;
    return r;
}

void llm_run(void) {
    H = (const llm_header_t *)llm_image;
    if (H->magic != LLM_MAGIC || H->dim > MAX_DIM || H->hidden > MAX_HIDDEN || H->seq_len > MAX_SEQ ||
        H->n_heads > MAX_HEADS) {
        puts_("bad image\n");
        return;
    }
    ops_consts_t c = {H->log2e, H->inv127_m, H->inv127_e, H->rms_eps, (int)H->exp2_bits,
                      (int)H->sig_range, (int)H->sig_step_bits,
                      AT(const uint32_t *, H->exp2_lut), AT(const uint32_t *, H->sig_lut)};
    ops_init(&c);

    const uint32_t L = H->n_layers, S = H->seq_len, D = H->dim, NH = H->n_heads;
    uint8_t *at = llm_scratch;
    K      = (int8_t *)carve(&at, L * S * D);
    VT     = (int8_t *)carve(&at, L * S * D);
    k_m    = (int32_t *)carve(&at, 4 * L * S * NH);
    k_e    = (int32_t *)carve(&at, 4 * L * S * NH);
    v_m    = (int32_t *)carve(&at, 4 * L * S * NH);
    v_e    = (int32_t *)carve(&at, 4 * L * S * NH);
    logits = (int32_t *)carve(&at, 4 * H->vocab);

    const int32_t *prompt = AT(const int32_t *, H->prompt);
    int token = prompt[0];
    puts_("T ");
    putu((uint32_t)token);
    uint32_t steps = H->steps < S ? H->steps : S;
    for (uint32_t pos = 0; pos < steps; pos++) {
        llm_mark(pos);
        forward(token, (int)pos);
        hash_logits(H->vocab);
        int next = pos + 1 < H->n_prompt ? prompt[pos + 1] : op_argmax(logits, H->vocab);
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
