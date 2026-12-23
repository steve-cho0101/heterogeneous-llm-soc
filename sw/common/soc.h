// soc.h: the SoC's MMIO and command interface (docs/spec.md, rtl/soc_pkg.sv)
//
// Rules for the core (out of order; regions in core/rtl/core_pkg.sv):
//   - Shared buffers (SHARED_BASE..) are uncached; the core's own data stays
//     in the first 64 KiB. Shared loads may run ahead, like any load.
//   - MMIO loads go in program order, never down a wrong path, and after
//     every older store has left.
//   - soc_fence(): later loads and stores wait until every earlier store is
//     acknowledged. Use it before a command that reads data the core just
//     wrote; soc_wait() ends with one, so results read after it are current.
#ifndef SOC_H
#define SOC_H

#include <stdint.h>

#define MMIO_BASE    0x20000000u
#define SHARED_BASE  0x40000000u

#define SYS_REG(off) (*(volatile uint32_t *)(MMIO_BASE + (off)))
#define SYS_CONSOLE  SYS_REG(0x000)
#define SYS_MARK     SYS_REG(0x004)
#define SYS_ID       SYS_REG(0x008)
#define SYS_CYCLE_LO SYS_REG(0x010)
#define SYS_CYCLE_HI SYS_REG(0x014)
#define SOC_ID       0x534F4331u

enum { UNIT_NPU = 1, UNIT_VPU = 2, UNIT_COPY = 3 };

#define UNIT_REG(u, off) (*(volatile uint32_t *)(MMIO_BASE + 0x1000u * (u) + (off)))
#define REG_CMD      0x000
#define REG_DONE     0x004
#define REG_ACCEPTED 0x008
#define REG_STATUS   0x00C

#define OP_COPY 1

// Command header: opcode, unit to wait on (0: none), words in the command
static inline uint32_t soc_header(uint32_t op, uint32_t wait_unit, uint32_t nwords)
{
    return op | wait_unit << 8 | nwords << 12;
}

// COPY: bytes from src to dst (all multiples of 64), after wait_unit's DONE
// reaches wait_count
static inline void soc_copy(uint32_t src, uint32_t dst, uint32_t bytes,
                            uint32_t wait_unit, uint32_t wait_count)
{
    volatile uint32_t *cmd = &UNIT_REG(UNIT_COPY, REG_CMD);
    *cmd = soc_header(OP_COPY, wait_unit, 5);
    *cmd = wait_count;
    *cmd = src;
    *cmd = dst;
    *cmd = bytes;
}

#define OP_MATVEC 1
#define OP_MATMUL 2
#define NPU_BANKS 4                     // input vectors per MATMUL, at most (rtl/npu.sv)

// VPU commands (rtl/vpu.sv for the arguments)
enum {
    VOP_DEQUANT = 1, VOP_RMSNORM = 2, VOP_QUANTIZE = 3, VOP_ROPE = 4, VOP_SOFTMAX = 5,
    VOP_MULSC = 6, VOP_SILU = 7, VOP_ADD = 8, VOP_ARGMAX = 9
};

// Any command: header, wait count, then the arguments
static inline void soc_cmd(uint32_t unit, uint32_t op, uint32_t wait_unit, uint32_t wait_count,
                           const uint32_t *arg, uint32_t nargs)
{
    volatile uint32_t *cmd = &UNIT_REG(unit, REG_CMD);
    *cmd = soc_header(op, wait_unit, nargs + 2);
    *cmd = wait_count;
    for (uint32_t i = 0; i < nargs; i++) *cmd = arg[i];
}

#define SOC_PTR(p) ((uint32_t)(uintptr_t)(p))

// NPU MATVEC (rtl/npu.sv): y[r] = rescale(sum_c w[r*ws + c] * x[c]) with row
// scale (rm, re)[r * ss] (ss 0 or 1) and vector scale (*vm, *ve), all read
// from memory. w, ws, x, y multiples of 64; rm, re 64-byte aligned when ss
// is 1; the rest word aligned.
static inline void soc_matvec(const void *w, uint32_t ws, uint32_t rows, uint32_t cols,
                              const void *x, const void *rm, const void *re, uint32_t ss,
                              const void *vm, const void *ve, void *y,
                              uint32_t wait_unit, uint32_t wait_count)
{
    volatile uint32_t *cmd = &UNIT_REG(UNIT_NPU, REG_CMD);
    *cmd = soc_header(OP_MATVEC, wait_unit, 13);
    *cmd = wait_count;
    *cmd = (uint32_t)(uintptr_t)w;
    *cmd = ws;
    *cmd = rows;
    *cmd = cols;
    *cmd = (uint32_t)(uintptr_t)x;
    *cmd = (uint32_t)(uintptr_t)rm;
    *cmd = (uint32_t)(uintptr_t)re;
    *cmd = ss;
    *cmd = (uint32_t)(uintptr_t)vm;
    *cmd = (uint32_t)(uintptr_t)ve;
    *cmd = (uint32_t)(uintptr_t)y;
}

// NPU MATMUL: n MATVECs (n <= NPU_BANKS) with one matrix, in about the time of
// one. Vector t: x + t * xs, y + t * ys (bytes, multiples of 64), scale vm[t], ve[t].
static inline void soc_matmul(const void *w, uint32_t ws, uint32_t rows, uint32_t cols,
                              const void *x, uint32_t xs, uint32_t n,
                              const void *rm, const void *re, uint32_t ss,
                              const void *vm, const void *ve, void *y, uint32_t ys,
                              uint32_t wait_unit, uint32_t wait_count)
{
    const uint32_t a[] = {SOC_PTR(w), ws, rows, cols, SOC_PTR(x), SOC_PTR(rm), SOC_PTR(re),
                          ss | n << 8, SOC_PTR(vm), SOC_PTR(ve), SOC_PTR(y), xs, ys};
    soc_cmd(UNIT_NPU, OP_MATMUL, wait_unit, wait_count, a, 13);
}

static inline void soc_fence(void)
{
    __asm__ volatile("fence" ::: "memory");
}

// Wait until unit's DONE reaches count (modulo 2^32)
static inline void soc_wait(uint32_t unit, uint32_t count)
{
    while ((int32_t)(UNIT_REG(unit, REG_DONE) - count) < 0) {}
    soc_fence();
}


static inline uint64_t soc_cycles(void)
{
    uint32_t hi, lo;
    do {
        hi = SYS_CYCLE_HI;
        lo = SYS_CYCLE_LO;
    } while (SYS_CYCLE_HI != hi);
    return (uint64_t)hi << 32 | lo;
}

static inline void soc_puts(const char *s)
{
    while (*s) SYS_CONSOLE = (uint8_t)*s++;
}

static inline void soc_putu(uint32_t v)
{
    char b[11];
    int n = 0;
    do b[n++] = (char)('0' + v % 10); while (v /= 10);
    while (n) SYS_CONSOLE = (uint8_t)b[--n];
}

#endif
