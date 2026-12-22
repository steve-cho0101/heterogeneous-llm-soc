// order.c: what the fences in soc.h are for
//
// Each trial: the core writes the trial number to src and a stale value to
// dst, starts a copy src -> dst, waits for DONE and reads dst. Two places need
// a fence:
//   - between the writes and the doorbell: the MMIO write can reach the
//     engine before the data write reaches memory
//   - between the DONE read and the read of dst: the dst read can run ahead
//     down the predicted loop exit, before the DONE read returns
// Mode 0 leaves both out, mode 1 has them (soc_fence, soc_wait). Fails if
// mode 1 ever reads a stale value; prints both counts.
#include "soc.h"

#define SRC ((volatile uint32_t *)(SHARED_BASE + 0x50000))
#define DST ((volatile uint32_t *)(SHARED_BASE + 0x60000))
#define TRIALS 64

int main(void)
{
    uint32_t n = UNIT_REG(UNIT_COPY, REG_DONE);
    uint32_t stale[2] = {0, 0};

    for (uint32_t mode = 0; mode < 2; mode++) {
        for (uint32_t t = 1; t <= TRIALS; t++) {
            uint32_t beats = 1 + t % 8;           // vary when the copy ends
            uint32_t last  = 16 * (beats - 1);
            SRC[last] = t;
            DST[last] = 0;
            if (mode) soc_fence();
            soc_copy(SHARED_BASE + 0x50000, SHARED_BASE + 0x60000, 64 * beats, 0, 0);
            n++;

            if (mode) soc_wait(UNIT_COPY, n);
            else      while ((int32_t)(UNIT_REG(UNIT_COPY, REG_DONE) - n) < 0) {}
            stale[mode] += DST[last] != t;
        }
    }

    soc_puts("order: stale without fences ");
    soc_putu(stale[0]);
    soc_puts(", with fences ");
    soc_putu(stale[1]);
    soc_puts("\n");
    return stale[1] != 0;
}
