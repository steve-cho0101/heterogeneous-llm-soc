// soc.h: the SoC's MMIO and command interface (docs/spec.md, rtl/soc_pkg.sv)
//
// Rules for the core (out of order, RVWMO, FENCE is a no-op):
//   - Shared buffers (SHARED_BASE..) are uncached; the core's own data stays
//     in the first 64 KiB.
//   - Commands are stores: the bridge sends an MMIO write only after every
//     earlier write is acknowledged, so a doorbell follows its data.
//   - After soc_wait(), read results through soc_after(): the address then
//     depends on the DONE value, so the loads can't issue before it returns.
//   - Poll loads are chained the same way (soc_wait): the core sends a
//     committed store only when no load is ready to issue, so a plain spin
//     loop can keep its own doorbell from ever leaving.
//   - The core forwards a store's data to a younger load of the same address
//     without going to the bus: don't read back a register just written.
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

// Zero that depends on c: add it to a result address
static inline uint32_t soc_dep(uint32_t c)
{
    uint32_t z;
    __asm__ volatile("sub %0, %1, %1" : "=r"(z) : "r"(c));
    return z;
}

// p, with an address that depends on z
#define soc_after(p, z) ((__typeof__(p))((uintptr_t)(p) + (z)))

// Wait until unit's DONE reaches count (modulo 2^32); returns a zero that
// depends on the last DONE value. Each poll's address depends on the one
// before, so one poll is in flight at a time.
static inline uint32_t soc_wait(uint32_t unit, uint32_t count)
{
    volatile uint32_t *done = &UNIT_REG(unit, REG_DONE);
    uint32_t d, z = 0;
    do {
        d = *soc_after(done, z);
        z = soc_dep(d);
    } while ((int32_t)(d - count) < 0);
    return z;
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
