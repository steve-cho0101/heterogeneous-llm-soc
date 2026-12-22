// main_soc.c - the model program on the SoC. The testbench loads the image
// at SHARED_BASE (+IMAGE=); the console and marker addresses are watched by
// the testbench until the MMIO block exists (build step 4).

#include "llm.h"

#define SHARED_BASE 0x40000000u
#define CONSOLE     ((volatile uint32_t *)0x20000000u)
#define MARK        ((volatile uint32_t *)0x20000004u)

const uint8_t *llm_image;
uint8_t       *llm_scratch;

void llm_putc(char c) { *CONSOLE = (uint8_t)c; }
void llm_mark(uint32_t v) { *MARK = v; }

int main(void) {
    llm_image = (const uint8_t *)SHARED_BASE;
    llm_scratch = (uint8_t *)(SHARED_BASE + ((const llm_header_t *)llm_image)->scratch);
    llm_run();
    return 0;
}
