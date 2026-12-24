// f2_aws.c - f2.h on an F2 instance, with the AWS SDK (libfpga_mgmt). Run as root.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "fpga_mgmt.h"
#include "fpga_pci.h"
#include "f2.h"

static pci_bar_handle_t regs = PCI_BAR_HANDLE_INIT, mem = PCI_BAR_HANDLE_INIT;

static void check(int rc, const char *what) {
    if (rc) {
        fprintf(stderr, "f2: %s failed (%d)\n", what, rc);
        exit(1);
    }
}

void f2_open(int slot) {
    check(fpga_mgmt_init(), "fpga_mgmt_init (run as root?)");
    check(fpga_pci_attach(slot, FPGA_APP_PF, APP_PF_BAR0, 0, &regs), "attaching BAR0 (is the image loaded?)");
    check(fpga_pci_attach(slot, FPGA_APP_PF, APP_PF_BAR4, 0, &mem), "attaching BAR4");
}

void f2_close(void) {
    fpga_pci_detach(regs);
    fpga_pci_detach(mem);
}

uint32_t f2_get(uint32_t reg) {
    uint32_t v;
    check(fpga_pci_peek(regs, reg, &v), "register read");
    return v;
}

void f2_set(uint32_t reg, uint32_t value) { check(fpga_pci_poke(regs, reg, value), "register write"); }

void f2_read(uint64_t addr, void *data, size_t n) {
    uint8_t *p = data;
    while (n) {
        if (addr % 8 == 0 && n >= 8) {
            uint64_t v;
            check(fpga_pci_peek64(mem, addr, &v), "memory read");
            memcpy(p, &v, 8);
            addr += 8, p += 8, n -= 8;
        } else {
            uint32_t v;
            check(fpga_pci_peek(mem, addr, &v), "memory read");
            memcpy(p, &v, 4);
            addr += 4, p += 4, n -= 4;
        }
    }
}

// Writes are posted. They are done once the last word reads back: the read
// follows them over PCIe, and the host's writes reach memory in order.
void f2_write(uint64_t addr, const void *data, size_t n) {
    const uint8_t *p = data;
    if (!n) return;
    while (n) {
        if (addr % 8 == 0 && n >= 8) {
            uint64_t v;
            memcpy(&v, p, 8);
            check(fpga_pci_poke64(mem, addr, v), "memory write");
            addr += 8, p += 8, n -= 8;
        } else {
            uint32_t v;
            memcpy(&v, p, 4);
            check(fpga_pci_poke(mem, addr, v), "memory write");
            addr += 4, p += 4, n -= 4;
        }
    }
    uint32_t want, got;
    memcpy(&want, p - 4, 4);
    for (int i = 0; i < 1000; i++) {
        f2_read(addr - 4, &got, 4);
        if (got == want) return;
    }
    fprintf(stderr, "f2: memory at %llx reads %08x, not %08x\n", (unsigned long long)(addr - 4), got, want);
    exit(1);
}

void f2_wait_us(unsigned us) { usleep(us); }
