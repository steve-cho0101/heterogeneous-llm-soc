// copy.c: the copy engine through the command interface
//   - data written by the core just before a doorbell is what the engine reads
//   - a chain of copies ordered by the wait field
//   - more command words than the FIFO holds (writes to CMD wait)
//   - a bad command sets STATUS and still completes
#include "soc.h"

#define A ((volatile uint32_t *)(SHARED_BASE + 0x00000))
#define B ((volatile uint32_t *)(SHARED_BASE + 0x10000))
#define C ((volatile uint32_t *)(SHARED_BASE + 0x20000))
#define D ((volatile uint32_t *)(SHARED_BASE + 0x30000))
#define WORDS 256                       // 1 KiB, 16 beats

static uint32_t pattern(uint32_t round, uint32_t i) { return (round << 24) ^ (i * 0x9E3779B1u); }

int main(void)
{
    int err = 0;
    uint32_t n = 0;                     // commands issued

    for (uint32_t round = 1; round <= 4; round++) {
        // Written just before the doorbell, A[0] (the first beat read) last:
        // the copy must see all of it
        for (uint32_t i = WORDS; i-- > 0;) A[i] = pattern(round, i);

        // A -> B -> C -> D, each waiting for the previous one
        soc_copy(SHARED_BASE + 0x00000, SHARED_BASE + 0x10000, WORDS * 4, 0, 0);
        soc_copy(SHARED_BASE + 0x10000, SHARED_BASE + 0x20000, WORDS * 4, UNIT_COPY, n + 1);
        soc_copy(SHARED_BASE + 0x20000, SHARED_BASE + 0x30000, WORDS * 4, UNIT_COPY, n + 2);
        n += 3;

        uint32_t z = soc_wait(UNIT_COPY, n);
        volatile uint32_t *d = soc_after(D, z), *b = soc_after(B, z);
        for (uint32_t i = 0; i < WORDS; i++)
            if (d[i] != pattern(round, i) || b[i] != pattern(round, i)) err |= 1;
    }

    // 40 commands (200 words) into a 64-word FIFO: one beat each, A[k] -> C[k]
    for (uint32_t k = 0; k < 40; k++) A[16 * k] = 0xC0DE0000u + k;
    for (uint32_t k = 0; k < 40; k++)
        soc_copy(SHARED_BASE + 64 * k, SHARED_BASE + 0x20000 + 64 * k, 64, 0, 0);
    n += 40;
    uint32_t z = soc_wait(UNIT_COPY, n);
    volatile uint32_t *c = soc_after(C, z);
    for (uint32_t k = 0; k < 40; k++)
        if (c[16 * k] != 0xC0DE0000u + k) err |= 2;

    // A bad command (bytes not a multiple of 64)
    if (UNIT_REG(UNIT_COPY, REG_STATUS) != 0) err |= 4;
    soc_copy(SHARED_BASE, SHARED_BASE + 0x40000, 100, 0, 0);
    n += 1;
    soc_wait(UNIT_COPY, n);
    if (UNIT_REG(UNIT_COPY, REG_STATUS) != 1) err |= 8;
    if (UNIT_REG(UNIT_COPY, REG_ACCEPTED) != n) err |= 16;

    soc_puts(err ? "copy: FAIL " : "copy: ok ");
    soc_putu((uint32_t)err);
    soc_puts("\n");
    return err;
}
