// ops.h - the fixed-point operations, in software: each matches the function
// of the same name in ref/fixed_ops.py bit for bit (tests/test_c_ops.py).
// Later steps send the same operations to the NPU and VPU instead.
//
// Activations are int32 Q16.16. A scale is a pair (m, e): m * 2^-e.

#ifndef OPS_H
#define OPS_H

#include <stdint.h>

typedef struct {
    int32_t log2e, inv127_m, inv127_e, rms_eps;
    int exp2_bits, sig_range, sig_step_bits;
    const uint32_t *exp2_lut, *sig_lut;
} ops_consts_t;

void ops_init(const ops_consts_t *c);

// y[r] = rescale(sum_c w[r*w_stride + c] * x[c]); row r's scale is
// (rm[r*s_stride], re[r*s_stride]) (s_stride 0: one scale for all rows)
void op_matvec(const int8_t *w, int w_stride, int rows, int cols, const int8_t *x,
               const int32_t *rm, const int32_t *re, int s_stride,
               int32_t vm, int32_t ve, int32_t *y);

// q[i*q_stride] = int8 of x[i]; one scale per group (sm[g], se[g])
void op_quantize(const int32_t *x, int n, int group, int8_t *q, int q_stride,
                 int32_t *sm, int32_t *se);

void op_dequant(const int8_t *q, int n, int32_t m, int32_t e, int32_t *y);
void op_rmsnorm(const int32_t *x, const int32_t *w, int n, int32_t *y);
void op_rope(int32_t *x, const int32_t *cos, const int32_t *sin, int n, int head_size);   // in place
void op_softmax(const int32_t *x, int n, int32_t *y);
// y[i] = x[i] * (m[i*s_stride], e[i*s_stride]), with out_frac fractional bits
void op_mul_scales(const int32_t *x, const int32_t *m, const int32_t *e, int s_stride, int n,
                   int out_frac, int32_t *y);
void op_silu_mul(const int32_t *a, const int32_t *b, int n, int32_t *y);
void op_add(const int32_t *a, const int32_t *b, int n, int32_t *y);
int  op_argmax(const int32_t *x, int n);

// Scale pairs
void pair_mul(int32_t am, int32_t ae, int32_t bm, int32_t be, int32_t *m, int32_t *e);

#endif
