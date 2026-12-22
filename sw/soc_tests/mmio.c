// mmio.c: the system block and the address decode
#include "soc.h"

#define UNMAPPED ((volatile uint32_t *)0x30000000u)

int main(void)
{
    int err = 0;

    if (SYS_ID != SOC_ID) err |= 1;

    // The cycle counter moves forward
    uint64_t t0 = soc_cycles();
    for (volatile int i = 0; i < 20; i++) {}
    uint64_t t1 = soc_cycles();
    if (t1 <= t0 || t1 - t0 > 100000) err |= 2;

    // Unmapped: reads 0, writes dropped. The core would forward the store's
    // data to a load right behind it, so read back after the store has left
    if (UNMAPPED[0] != 0) err |= 4;
    UNMAPPED[0] = 0x12345678u;
    for (volatile int i = 0; i < 50; i++) {}
    if (UNMAPPED[0] != 0) err |= 8;

    // Write-only and unused registers read 0; reads have no side effects
    if (SYS_CONSOLE != 0 || SYS_REG(0x0F0) != 0) err |= 16;
    if (UNIT_REG(UNIT_NPU, REG_DONE) != 0 || UNIT_REG(UNIT_VPU, REG_STATUS) != 0) err |= 32;
    uint32_t a = UNIT_REG(UNIT_COPY, REG_ACCEPTED), b = UNIT_REG(UNIT_COPY, REG_ACCEPTED);
    if (a != 0 || b != 0) err |= 64;

    soc_puts(err ? "mmio: FAIL " : "mmio: ok ");
    soc_putu((uint32_t)err);
    soc_puts("\n");
    return err;
}
