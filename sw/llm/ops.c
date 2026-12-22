// ops.c - see ops.h. Integer only; 64-bit products come from 32-bit
// operands, so RV32IM does them with mul/mulh. Divisions and the square
// root are one per vector.

#include "ops.h"

#define I32_MIN (-2147483647 - 1)
#define I32_MAX 2147483647
#define Q 16

static ops_consts_t K;

void ops_init(const ops_consts_t *c) { K = *c; }

static inline int64_t mul(int32_t a, int32_t b) { return (int64_t)a * (int64_t)b; }

// Round half up: (v + 2^(s-1)) >> s, 1 <= s <= 62
static inline int64_t rs(int64_t v, int s) { return (v + ((int64_t)1 << (s - 1))) >> s; }

static inline int32_t sat32(int64_t v) {
    return v > I32_MAX ? I32_MAX : v < I32_MIN ? I32_MIN : (int32_t)v;
}

static inline int bitlen32(uint32_t v) { return v ? 32 - __builtin_clz(v) : 0; }
static inline int bitlen64(uint64_t v) { return v ? 64 - __builtin_clzll(v) : 0; }

static uint32_t isqrt64(uint64_t v) {
    uint64_t r = 0, bit = (uint64_t)1 << 62;
    while (bit > v) bit >>= 2;
    while (bit) {
        if (v >= r + bit) { v -= r + bit; r = (r >> 1) + bit; }
        else r >>= 1;
        bit >>= 2;
    }
    return (uint32_t)r;
}

void pair_mul(int32_t am, int32_t ae, int32_t bm, int32_t be, int32_t *m, int32_t *e) {
    if (am == 0 || bm == 0) { *m = 0; *e = 31; return; }
    int64_t p = mul(am, bm);
    int64_t r;
    if (p >= (int64_t)1 << 61) { r = rs(p, 31); *e = ae + be - 31; }
    else                       { r = rs(p, 30); *e = ae + be - 30; }
    if (r == (int64_t)1 << 31) { r = (int64_t)1 << 30; *e -= 1; }
    *m = (int32_t)r;
}

void op_matvec(const int8_t *w, int w_stride, int rows, int cols, const int8_t *x,
               const int32_t *rm, const int32_t *re, int s_stride,
               int32_t vm, int32_t ve, int32_t *y) {
    for (int r = 0; r < rows; r++) {
        const int8_t *row = w + r * w_stride;
        int32_t acc = 0;
        int c = 0;
        // Four weights per load (rows are word aligned when w_stride is)
        if (((uintptr_t)row & 3) == 0) {
            const uint32_t *row4 = (const uint32_t *)row;
            for (; c + 4 <= cols; c += 4) {
                uint32_t v = row4[c >> 2];
                acc += (int8_t)v * x[c] + (int8_t)(v >> 8) * x[c + 1] +
                       (int8_t)(v >> 16) * x[c + 2] + (int8_t)(v >> 24) * x[c + 3];
            }
        }
        for (; c < cols; c++) acc += row[c] * x[c];
        int32_t t = sat32(rs(mul(acc, rm[r * s_stride]), re[r * s_stride] - Q));
        y[r] = sat32(rs(mul(t, vm), ve));
    }
}

void op_quantize(const int32_t *x, int n, int group, int8_t *q, int q_stride,
                 int32_t *sm, int32_t *se) {
    for (int g = 0; g < n / group; g++) {
        const int32_t *xs = x + g * group;
        int64_t m = 1;
        for (int i = 0; i < group; i++) {
            int64_t a = xs[i] < 0 ? -(int64_t)xs[i] : xs[i];
            if (a > m) m = a;
        }
        if (m > I32_MAX) m = I32_MAX;
        int b = bitlen32((uint32_t)m);
        int32_t r = (int32_t)(((uint64_t)127 << (b + 23)) / (uint64_t)m);
        for (int i = 0; i < group; i++) {
            int64_t v = rs(mul(xs[i], r), b + 23);
            q[(g * group + i) * q_stride] = (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v);
        }
        // scale = pair_from_int(m) * INV127
        int pm = (int32_t)(m << (31 - b)), pe = 31 - b;
        pair_mul(pm, pe, K.inv127_m, K.inv127_e, &sm[g], &se[g]);
    }
}

void op_dequant(const int8_t *q, int n, int32_t m, int32_t e, int32_t *y) {
    for (int i = 0; i < n; i++) y[i] = sat32(rs(mul(q[i], m), e - Q));
}

void op_rmsnorm(const int32_t *x, const int32_t *w, int n, int32_t *y) {
    int64_t ss = 0;
    for (int i = 0; i < n; i++) {
        int64_t sq = mul(x[i], x[i]);
        ss = (ss > INT64_MAX - sq) ? INT64_MAX : ss + sq;   // saturating
    }
    uint64_t v = (uint64_t)(ss / n) + (uint64_t)K.rms_eps;
    int k = (62 - bitlen64(v)) / 2;
    if (k < 0) k = 0;
    uint32_t r = isqrt64(v << (2 * k));
    int32_t inv = (int32_t)(((uint64_t)1 << 60) / r);
    for (int i = 0; i < n; i++) {
        int32_t z = sat32(rs(mul(x[i], inv), 44 - k));
        y[i] = sat32(rs(mul(z, w[i]), Q));
    }
}

void op_rope(int32_t *x, const int32_t *cos, const int32_t *sin, int n, int head_size) {
    for (int i = 0; i < n; i += 2) {
        int j = (i % head_size) >> 1;
        int32_t x0 = x[i], x1 = x[i + 1];
        x[i]     = sat32(rs(mul(x0, cos[j]) - mul(x1, sin[j]), 30));
        x[i + 1] = sat32(rs(mul(x0, sin[j]) + mul(x1, cos[j]), 30));
    }
}

static int32_t exp_neg(int32_t d) {
    int64_t y = rs(mul(d, K.log2e), 30);
    int64_t n = y >> Q;                       // <= 0
    int32_t f = (int32_t)(y & ((1 << Q) - 1));
    int sh = Q - K.exp2_bits;
    int i = f >> sh, fr = f & ((1 << sh) - 1);
    int64_t lo = K.exp2_lut[i], hi = K.exp2_lut[i + 1];
    int64_t v = lo + rs((hi - lo) * fr, sh);
    int64_t s = 14 - n;
    return s > 62 ? 0 : (int32_t)rs(v, (int)s);
}

void op_softmax(const int32_t *x, int n, int32_t *y) {
    int32_t mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    int64_t sum = 0;
    for (int i = 0; i < n; i++) {
        int64_t d = (int64_t)x[i] - mx;
        y[i] = exp_neg(d < I32_MIN ? I32_MIN : (int32_t)d);
        sum += y[i];
    }
    int32_t r = (int32_t)(((uint64_t)1 << 46) / (uint64_t)sum);
    for (int i = 0; i < n; i++) y[i] = (int32_t)rs(mul(y[i], r), 30);
}

void op_mul_scales(const int32_t *x, const int32_t *m, const int32_t *e, int s_stride, int n,
                   int out_frac, int32_t *y) {
    for (int i = 0; i < n; i++)
        y[i] = sat32(rs(mul(x[i], m[i * s_stride]), e[i * s_stride] - (out_frac - Q)));
}

static int64_t sigmoid_q30(int32_t a) {
    int64_t u = (int64_t)a + ((int64_t)K.sig_range << Q);
    int64_t top = ((int64_t)2 * K.sig_range << Q) - 1;
    if (u < 0) u = 0;
    if (u > top) u = top;
    int sh = Q - K.sig_step_bits;
    int i = (int)(u >> sh), fr = (int)(u & ((1 << sh) - 1));
    int64_t lo = K.sig_lut[i], hi = K.sig_lut[i + 1];
    return lo + rs((hi - lo) * fr, sh);
}

void op_silu_mul(const int32_t *a, const int32_t *b, int n, int32_t *y) {
    for (int i = 0; i < n; i++) {
        int32_t s = sat32(rs(mul(a[i], (int32_t)sigmoid_q30(a[i])), 30));
        y[i] = sat32(rs(mul(s, b[i]), Q));
    }
}

void op_add(const int32_t *a, const int32_t *b, int n, int32_t *y) {
    for (int i = 0; i < n; i++) y[i] = sat32((int64_t)a[i] + b[i]);
}

int op_argmax(const int32_t *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[best]) best = i;
    return best;
}
