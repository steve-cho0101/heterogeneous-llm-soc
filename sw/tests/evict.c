// evict.c - the D-cache writes a dirty line back and reads it again soon
// after. First every line of A is written (dirty, and the stores drain, so
// later loads cannot forward from them). Then for each line: load B (same
// index, so A is evicted and written back), load A again. The read of A must
// see the write-back (line_axi holds reads until writes are acknowledged).
// Run with WR_DELAY > 0 so the read can pass the write in memory.
// Conflicts at 4 KiB, the default D-cache size, and at any smaller power of two.

#include <stdint.h>

#define WAY 1024                          // words: 4 KiB
static volatile uint32_t a[WAY], b[WAY];

int main(void) {
    int err = 0;
    for (uint32_t r = 1; r <= 4; r++) {
        for (uint32_t i = 0; i < WAY; i += 4) a[i] = (r << 24) ^ (i * 0x9E3779B1u);
        for (uint32_t i = 0; i < WAY; i += 4) {
            (void)b[i];                                   // evicts a[i]'s line
            err |= a[i] != ((r << 24) ^ (i * 0x9E3779B1u));
        }
    }
    return err;
}
