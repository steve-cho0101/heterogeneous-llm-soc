// draft.h - guessing the next tokens, so one pass can check several. The rules
// are ref/draft.py's, guess for guess.

#ifndef DRAFT_H
#define DRAFT_H

#include <stdint.h>

#define DRAFT_MAX 3                     // guesses at a time: with the token itself, a batch of 4

// The tokens expected after text[0 .. len - 1]: writes at most limit of them
// at text + len and returns how many. table: 2**bits slots of {hash of the last
// 1 to 4 tokens, next token | sureness << 16}; empty: 0, 0.
int draft_guess(uint16_t *text, int len, const uint32_t *table, uint32_t bits, uint32_t threshold, int limit);

#endif
