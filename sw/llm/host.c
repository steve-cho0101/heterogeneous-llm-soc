// host.c - runs the model program natively, for testing against the Python
// reference quickly:  build/llm/host <image>

#include <stdio.h>
#include <stdlib.h>

#include "llm.h"

const uint8_t *llm_image;
uint8_t       *llm_scratch;

void llm_putc(char c) { putchar(c); }
void llm_mark(uint32_t v) { (void)v; }

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <image>\n", argv[0]); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *img = aligned_alloc(64, (size_t)(n + 63) / 64 * 64);
    if (fread(img, 1, (size_t)n, f) != (size_t)n) { perror("read"); return 2; }
    fclose(f);
    const llm_header_t *h = (const llm_header_t *)img;
    llm_image = img;
    llm_scratch = aligned_alloc(64, (h->scratch_bytes + 63) / 64 * 64);
    llm_run();
    return 0;
}
