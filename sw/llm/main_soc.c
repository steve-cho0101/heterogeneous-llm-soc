// main_soc.c - the model program on the SoC. The testbench loads the image
// at SHARED_BASE (+IMAGE=).

#include "llm.h"
#include "soc.h"

const uint8_t *llm_image;
uint8_t       *llm_scratch;

void llm_putc(char c) { SYS_CONSOLE = (uint8_t)c; }
void llm_mark(uint32_t v) { SYS_MARK = v; }

int main(void) {
    llm_image = (const uint8_t *)SHARED_BASE;
    llm_scratch = (uint8_t *)(SHARED_BASE + ((const llm_header_t *)llm_image)->scratch);
    llm_run();
    return 0;
}
