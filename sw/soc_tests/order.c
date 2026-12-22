// order.c: why results are read through soc_after()
//
// Each trial: the core sets dst to a stale value, the engine copies the trial
// number over it, the core waits for DONE and reads dst. Read without the
// dependency on DONE, it can issue down the predicted loop exit before the
// DONE read that ends the loop returns, and see the stale value. With it,
// it can't. Fails if the dependent read is ever stale; prints both counts.
#include "soc.h"

#define SRC ((volatile uint32_t *)(SHARED_BASE + 0x50000))
#define DST ((volatile uint32_t *)(SHARED_BASE + 0x60000))
#define TRIALS 64

int main(void)
{
    uint32_t n = UNIT_REG(UNIT_COPY, REG_DONE);
    uint32_t stale_dep = 0, stale_nodep = 0;

    for (uint32_t mode = 0; mode < 2; mode++) {
        for (uint32_t t = 1; t <= TRIALS; t++) {
            uint32_t beats = 1 + t % 8;           // vary when the copy ends
            uint32_t last  = 16 * (beats - 1);
            SRC[last] = t;
            DST[last] = 0;
            soc_copy(SHARED_BASE + 0x50000, SHARED_BASE + 0x60000, 64 * beats, 0, 0);
            n++;

            uint32_t v;
            if (mode == 0) {
                soc_wait(UNIT_COPY, n);
                v = DST[last];
                stale_nodep += v != t;
            } else {
                uint32_t z = soc_wait(UNIT_COPY, n);
                v = soc_after(DST, z)[last];
                stale_dep += v != t;
            }
        }
    }

    soc_puts("order: stale without dependency ");
    soc_putu(stale_nodep);
    soc_puts(", with dependency ");
    soc_putu(stale_dep);
    soc_puts("\n");
    return stale_dep != 0;
}
