// uncached.c - loads and stores in the shared (uncached) range, through the
// router, word_axi and AXI. Returns 0 if every value read back is right; the
// commit trace is also compared with the reference model.

#include <stdint.h>

#define SHARED ((volatile uint8_t *)0x40000000u)

static uint32_t cached_buf[64];

static uint32_t hash(uint32_t x) { return x * 2654435761u ^ (x >> 7); }

int main(void) {
    volatile uint32_t *w = (volatile uint32_t *)SHARED;
    volatile uint16_t *h = (volatile uint16_t *)(SHARED + 0x1000);
    volatile uint8_t  *b = SHARED + 0x2000;
    int err = 0;

    // Words at every lane of several 64-byte beats
    for (int i = 0; i < 64; i++) w[i] = hash(i);
    for (int i = 0; i < 64; i++) err |= w[i] != hash(i);

    // Store then load of the same address at once: the load must see the store
    for (int i = 0; i < 32; i++) {
        w[100 + i] = hash(i + 1000);
        err |= w[100 + i] != hash(i + 1000);
    }

    // Halves and bytes, with sign extension, at every offset
    for (int i = 0; i < 64; i++) h[i] = (uint16_t)(0x8000 + 37 * i);
    for (int i = 0; i < 64; i++) err |= (int16_t)h[i] != (int16_t)(0x8000 + 37 * i);
    for (int i = 0; i < 128; i++) b[i] = (uint8_t)(0x80 + 3 * i);
    for (int i = 0; i < 128; i++) err |= (int8_t)b[i] != (int8_t)(0x80 + 3 * i);

    // A byte store into a word: only its lane changes
    w[200] = 0x11223344u;
    b[-0x2000 + 4 * 200 + 2] = 0xAB;
    err |= w[200] != 0x11AB3344u;

    // Many independent loads at once (answers may come back out of order)
    uint32_t s = 0;
    for (int i = 0; i < 64; i += 8)
        s += w[i] + w[i + 1] + w[i + 2] + w[i + 3] + w[i + 4] + w[i + 5] + w[i + 6] + w[i + 7];
    uint32_t t = 0;
    for (int i = 0; i < 64; i++) t += hash(i);
    err |= s != t;

    // Cached -> uncached -> cached copy
    for (int i = 0; i < 64; i++) cached_buf[i] = hash(i + 7);
    for (int i = 0; i < 64; i++) w[300 + i] = cached_buf[i];
    for (int i = 0; i < 64; i++) cached_buf[i] = 0;
    for (int i = 0; i < 64; i++) cached_buf[i] = w[300 + i];
    for (int i = 0; i < 64; i++) err |= cached_buf[i] != hash(i + 7);

    // Far apart in the range
    volatile uint32_t *far = (volatile uint32_t *)0x7FFFFF00u;
    far[0] = 0xCAFEF00Du;
    err |= far[0] != 0xCAFEF00Du;
    err |= w[0] != hash(0);

    return err;
}
