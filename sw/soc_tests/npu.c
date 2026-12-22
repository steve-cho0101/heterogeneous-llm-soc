// npu.c: NPU matvec against op_matvec (sw/llm/ops.c, bit-exact with
// ref/fixed_ops.py) on random data
//   - sizes around the edges: 1 row/col, a group of 16 +- 1, a tile of 64 +- 1,
//     the model's shapes, MAX_COLS
//   - row scales per row and shared (one word anywhere), saturation; the
//     vector scale read from memory
//   - garbage past cols in w and x (must not count), rows past the end not
//     written (the rest of y's last beat keeps its value)
//   - several commands queued at once; a command waiting on the copy engine
//   - a bad command: STATUS bit 0, still completes
#include "soc.h"
#include "ops.h"

#define W   ((int8_t *)(SHARED_BASE + 0x100000))
#define X   ((int8_t *)(SHARED_BASE + 0x200000))
#define XS  ((int8_t *)(SHARED_BASE + 0x201000))     // staging for the copy case
#define RM  ((int32_t *)(SHARED_BASE + 0x210000))
#define RE  ((int32_t *)(SHARED_BASE + 0x220000))
#define VS  ((int32_t *)(SHARED_BASE + 0x230000))     // vector scale: m at word 3, e at word 20
#define Y   ((int32_t *)(SHARED_BASE + 0x300000))     // one 16 KiB slot per queued command
#define GUARD 0x5EA1ED00u

static int32_t ref[1024];
static uint32_t seed = 12345;

static uint32_t rnd(void) { seed = seed * 1664525u + 1013904223u; return seed; }

static void fill(void *p, uint32_t bytes)
{
    volatile uint32_t *q = p;
    for (uint32_t i = 0; i < bytes / 4; i++) q[i] = rnd();
}

typedef struct { uint32_t rows, cols, ss, ws_extra, sat; } case_t;

static const case_t cases[] = {
    {1, 1, 1, 0, 0},   {16, 64, 1, 0, 0},  {17, 65, 1, 64, 0}, {33, 130, 0, 0, 0},
    {288, 288, 1, 0, 0}, {48, 768, 1, 0, 0}, {100, 48, 1, 0, 1}, {5, 1024, 0, 128, 0},
    {64, 200, 1, 0, 1}, {15, 63, 0, 0, 0},
};
#define NCASES (sizeof cases / sizeof cases[0])

static uint32_t ws_of(const case_t *t) { return ((t->cols + 63) & ~63u) + t->ws_extra; }

// Scales: per row, or one at word 5 (not beat aligned) when ss is 0; the
// vector scale in memory too (m and e in different beats)
static void scales(const case_t *t, int32_t *vm, int32_t *ve)
{
    for (uint32_t r = 0; r < 1024; r++) {
        RM[r] = (int32_t)(0x40000000u + (rnd() & 0x3FFFFFFFu));
        RE[r] = t->sat ? 17 + (int32_t)(rnd() % 4) : 30 + (int32_t)(rnd() % 12);
    }
    *vm = (int32_t)(0x40000000u + (rnd() & 0x3FFFFFFFu));
    *ve = t->sat ? 1 + (int32_t)(rnd() % 4) : 20 + (int32_t)(rnd() % 12);
    VS[3] = *vm;
    VS[20] = *ve;
}

static int check(const case_t *t, volatile int32_t *y)
{
    int err = 0;
    for (uint32_t r = 0; r < t->rows; r++) err |= y[r] != ref[r];
    for (uint32_t r = t->rows; r < ((t->rows + 15) & ~15u); r++) err |= (uint32_t)y[r] != GUARD + r;
    return err;
}

static void guard(volatile int32_t *y, uint32_t rows)
{
    for (uint32_t r = 0; r < ((rows + 15) & ~15u); r++) y[r] = (int32_t)(GUARD + r);
}

static void expect(const case_t *t, int32_t vm, int32_t ve)
{
    const int32_t *rm = t->ss ? RM : RM + 5, *re = t->ss ? RE : RE + 5;
    op_matvec(W, (int)ws_of(t), (int)t->rows, (int)t->cols, X, rm, re, (int)t->ss, vm, ve, ref);
}

int main(void)
{
    int err = 0;
    uint32_t n = 0;                     // NPU commands issued
    uint32_t nc = UNIT_REG(UNIT_COPY, REG_DONE);

    // One at a time
    for (uint32_t i = 0; i < NCASES; i++) {
        const case_t *t = &cases[i];
        int32_t vm, ve;
        fill(W, t->rows * ws_of(t));
        fill(X, 1024);
        scales(t, &vm, &ve);
        guard(Y, t->rows);
        const int32_t *rm = t->ss ? RM : RM + 5, *re = t->ss ? RE : RE + 5;

        uint64_t t0 = soc_cycles();
        soc_matvec(W, ws_of(t), t->rows, t->cols, X, rm, re, t->ss, VS + 3, VS + 20, Y, 0, 0);
        uint32_t z = soc_wait(UNIT_NPU, ++n);
        uint64_t t1 = soc_cycles();

        expect(t, vm, ve);
        int e = check(t, soc_after(Y, z));
        err |= e;
        soc_puts("npu: ");
        soc_putu(t->rows);
        soc_puts("x");
        soc_putu(t->cols);
        soc_puts(e ? " FAIL" : " ok");
        soc_puts(" cycles ");
        soc_putu((uint32_t)(t1 - t0));
        soc_puts("\n");
    }

    // Four queued at once (same data, own outputs), then one wait
    {
        const case_t *t = &cases[3];
        int32_t vm, ve;
        fill(W, t->rows * ws_of(t));
        fill(X, 1024);
        scales(t, &vm, &ve);
        for (uint32_t k = 0; k < 4; k++) guard(Y + 4096 * k, t->rows);
        for (uint32_t k = 0; k < 4; k++)
            soc_matvec(W, ws_of(t), t->rows, t->cols, X, RM + 5, RE + 5, 0, VS + 3, VS + 20, Y + 4096 * k, 0, 0);
        n += 4;
        uint32_t z = soc_wait(UNIT_NPU, n);
        expect(t, vm, ve);
        for (uint32_t k = 0; k < 4; k++) err |= check(t, soc_after(Y + 4096 * k, z)) << 1;
    }

    // x arrives by the copy engine; the NPU command waits for it
    {
        const case_t *t = &cases[5];
        int32_t vm, ve;
        fill(W, t->rows * ws_of(t));
        fill(XS, 1024);
        for (uint32_t i = 0; i < 1024 / 4; i++) ((volatile uint32_t *)X)[i] = 0;
        scales(t, &vm, &ve);
        guard(Y, t->rows);
        // A long copy first (256 KiB, about 4K cycles), so x lands well after
        // the NPU command is in its queue
        soc_copy(SHARED_BASE + 0x400000, SHARED_BASE + 0x440000, 0x40000, 0, 0);
        soc_copy((uint32_t)(uintptr_t)XS, (uint32_t)(uintptr_t)X, 1024, 0, 0);
        soc_matvec(W, ws_of(t), t->rows, t->cols, X, RM, RE, 1, VS + 3, VS + 20, Y, UNIT_COPY, nc + 2);
        uint32_t z = soc_wait(UNIT_NPU, ++n);
        expect(t, vm, ve);
        err |= check(t, soc_after(Y, z)) << 2;
    }

    // A bad command (x not 64-byte aligned)
    if (UNIT_REG(UNIT_NPU, REG_STATUS) != 0) err |= 8;
    soc_matvec(W, 64, 1, 1, X + 4, RM, RE, 1, VS + 3, VS + 20, Y, 0, 0);
    soc_wait(UNIT_NPU, ++n);
    if (UNIT_REG(UNIT_NPU, REG_STATUS) != 1) err |= 16;

    soc_puts(err ? "npu: FAIL " : "npu: ok ");
    soc_putu((uint32_t)err);
    soc_puts("\n");
    return err;
}
