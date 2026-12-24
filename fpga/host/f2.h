// f2.h - the FPGA as the host sees it: registers (PCIe BAR0) and the SoC's
// memory (BAR4). f2_aws.c is the real one, fpga/sim/f2_sim.cpp the simulated one.

#ifndef F2_H
#define F2_H

#include <stddef.h>
#include <stdint.h>

// Registers (fpga/rtl/f2_pkg.sv)
enum {
    R_ID = 0x00, R_CTRL = 0x04, R_STATUS = 0x08, R_EXIT = 0x0C,
    R_EV_VALUE = 0x10, R_EV_INFO = 0x14, R_EV_CYCLE = 0x18, R_EV_POP = 0x1C,
    R_TICK_SOC = 0x20, R_TICK_REF = 0x24, R_RD_ERR = 0x28,
    R_CLR_LINE = 0x2C, R_CLR_N = 0x30
};
#define F2_ID       0x314D4C4Cu
#define CTRL_RUN    1u
#define CTRL_HALF   2u              // half clock; change it only with run 0
#define ST_DDR      1u
#define ST_LOCKED   2u
#define ST_HALT     4u
#define ST_BUSY     8u              // SoC memory requests not answered yet
#define ST_LOST     16u             // events lost: the FIFO was full
#define ST_CLEAR    32u             // clearing memory
#define EV_VALID    0x80000000u
#define EV_MARK     0x40000000u

#ifdef __cplusplus
extern "C" {
#endif

// Any failure prints a message and exits
void     f2_open(int slot);
void     f2_close(void);
uint32_t f2_get(uint32_t reg);
void     f2_set(uint32_t reg, uint32_t value);
void     f2_write(uint64_t addr, const void *data, size_t n);   // in memory when it returns; addr and n multiples of 4
void     f2_read(uint64_t addr, void *data, size_t n);
void     f2_wait_us(unsigned us);

#ifdef __cplusplus
}
#endif
#endif
