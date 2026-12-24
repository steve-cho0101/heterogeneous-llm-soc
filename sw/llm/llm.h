// llm.h - the model image (written by ref/export.py; the two must agree) and
// the hooks each platform provides (SoC: main_soc.c; host: host.c).

#ifndef LLM_H
#define LLM_H

#include <stdint.h>

#define LLM_MAGIC 0x324D4C4Cu   // "LLM2"
#define A64(n)    (((n) + 63u) & ~63u)   // matrix rows are padded to this (bytes)

// Header: 48 words at the start of the image. Offsets are from the image base.
typedef struct {
    uint32_t magic;
    uint32_t dim, hidden, n_layers, n_heads, vocab, seq_len;
    uint32_t n_prompt, steps, prompt;          // the run: prompt tokens (int32)
    int32_t  log2e, inv127_m, inv127_e, rms_eps, p_row_m, p_row_e, p_frac;
    uint32_t exp2_bits, sig_range, sig_step_bits;
    uint32_t emb_w, emb_m, emb_e;               // embedding / classifier (int8, scale pairs)
    uint32_t rms_final, rope_cos, rope_sin;     // int32
    uint32_t exp2_lut, sig_lut;                 // uint32
    uint32_t layers;                            // n_layers x llm_layer_t
    uint32_t scratch, scratch_bytes;            // free area after the image
    uint32_t flags;                             // LLM_ALL_LOGITS, LLM_CHAT
    uint32_t n_kv_heads;                        // K and V heads; n_heads / n_kv_heads heads share one
    uint32_t ffn_blocks, w2b;                   // W2 in 1 to 4 blocks of columns; w2b: those after the first, [layer][block - 1] llm_matrix_t
    uint32_t stop;                              // bit t: generating token t ends the run
    uint32_t turn;                              // LLM_CHAT: goes up when the host has written the next message
    uint32_t draft, draft_bits, draft_threshold; // table of guesses (draft.h); 0: none
    uint32_t reserved[8];
} llm_header_t;

#define LLM_CHAT       2u            // make chat (LLM_DEMO build): messages come one by one
#define LLM_NEXT_TURN  0xFFFFFFFEu   // the mark that asks the host for one

#define LLM_ALL_LOGITS 1u   // logits at every position; else none for prompt tokens before the last

typedef struct { uint32_t w, m, e; } llm_matrix_t;   // int8 rows (stride A64(cols)); int32 scale pairs per row

typedef struct {
    uint32_t rms_att, rms_ffn;                  // int32 Q16.16
    llm_matrix_t wq, wk, wv, wo, w1, w2, w3;
} llm_layer_t;

// Platform hooks
extern const uint8_t *llm_image;               // the image base
extern uint8_t       *llm_scratch;             // header->scratch_bytes of writable memory
void llm_putc(char c);
void llm_mark(uint32_t v);                     // a timing marker (SoC: the testbench prints the cycle)

// Runs the prompt and steps in the header; prints "T <tokens>\nH <hash>\n"
void llm_run(void);

#endif
