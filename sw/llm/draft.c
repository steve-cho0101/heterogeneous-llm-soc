// draft.c - see draft.h and ref/draft.py

#include "draft.h"

#define ORDER   4
#define OWN_MAX 6
static const uint8_t own_sure[OWN_MAX + 1] = {0, 0, 77, 115, 141, 166, 192};   // by length of the match

int draft_guess(uint16_t *text, int len, const uint32_t *table, uint32_t bits, uint32_t threshold, int limit) {
    const uint32_t mask = (1u << bits) - 1;
    uint32_t p = 256;
    int end = len;                      // text and guesses so far

    while (end - len < limit) {
        uint32_t tok = 0, sure = 0;

        // The most recent longest match of the last tokens, earlier in the text
        int best = 1;
        const uint16_t last = text[end - 1];
        for (int j = len - 1; j > 1; j--) {
            if (text[j - 1] != last) continue;
            int n = 1;
            while (n < OWN_MAX && n < j && n < end && text[j - 1 - n] == text[end - 1 - n]) n++;
            if (n > best) {
                best = n;
                tok = text[j];
                if (n == OWN_MAX) break;
            }
        }
        sure = own_sure[best];

        // The table's longest entry
        uint32_t h[ORDER], x = 0x811C9DC5u;
        int n = 0;
        for (; n < ORDER && n < end; n++) h[n] = x = (x ^ text[end - 1 - n]) * 0x01000193u;
        while (n--) {
            uint32_t i = (h[n] ^ h[n] >> 15) & mask, v;
            while ((v = table[2 * i + 1]) && table[2 * i] != h[n]) i = (i + 1) & mask;
            if (v) {
                if (v >> 16 > sure) {
                    tok = v & 0xFFFF;
                    sure = v >> 16;
                }
                break;
            }
        }

        p = p * sure >> 8;
        if (p < threshold) break;
        text[end++] = (uint16_t)tok;
    }
    return end - len;
}
