// A prompt chunk's shared host memory: offsets, flags, descriptor. Plain C. card/fill_slab.zig has the same layout.

// PROMPT.md, beside the card's kernels, says who writes what and when. card/fill_slab_test.zig compares: change both.

// Offsets are bytes from this mapping's start. The head, fault lines and epoch are where dsv41_card_slab.h has them.

#ifndef TF_DS_CARD_FILL_SLAB_H
#define TF_DS_CARD_FILL_SLAB_H
#include "dsv41_card_slab.h"

#define TF_DS_FILL_MAGIC 0x46534344u // "DCSF"
#define TF_DS_FILL_VERSION 1u

// shapes
#define TF_DS_FILL_ROWS 2048      // rows a chunk at most
#define TF_DS_FILL_PARTS 3        // parts a chunk at most
#define TF_DS_FILL_PART_ROWS 1024 // rows a part at most
#define TF_DS_FILL_PART_STEP 128  // a part starts at a multiple of this
#define TF_DS_FILL_LAYERS 20      // the layers the card runs whole; layer 20 hands back
#define TF_DS_FILL_HC 4
#define TF_DS_FILL_BACK_ROWS 128
#define TF_DS_FILL_EG_K 3072 // one rank's Engram columns

// the descriptor, where the decode slab has its own (the epoch first in both)
#define TF_DS_FILL_DESC_OFF 0x2000

// flags: u32 at OFF + part * 4096 + index * 64; the value is the chunk's epoch
#define TF_DS_FILL_XFF_OFF 0x3000    // [part][layer 0..20]
#define TF_DS_FILL_OWN0F_OFF 0x6000  // [part][layer]
#define TF_DS_FILL_OWN1F_OFF 0x9000  // [part][layer]
#define TF_DS_FILL_EMBF_OFF 0xC000   // [part][0]
#define TF_DS_FILL_EG0F_OFF 0xF000   // [part][j]: Engram layer 1 (j = 0), 14 (j = 1)
#define TF_DS_FILL_EG1F_OFF 0x12000  // [part][j]
#define TF_DS_FILL_BACKF_OFF 0x15000 // [0][0]

// data: row r is the CHUNK's row (part p: cut[p] .. cut[p + 1] - 1)
#define TF_DS_FILL_XF_OFF 0x20000       // bf16 [2048, 5120]
#define TF_DS_FILL_OWN1_OFF 0x1420000   // fp32 [2048, 5120]  rank 1's partial
#define TF_DS_FILL_BACK_H_OFF 0x3C20000 // bf16 [128, 4, 5120]  row 0 is the chunk's row back_first
#define TF_DS_FILL_BACK_PRE_OFF 0x4120000 // fp32 [128, 4]  the same rows
#define TF_DS_FILL_EG1_OFF 0x4130000    // bf16 [2][2048, 3072]  rank 1's columns (the second 3072)
#define TF_DS_FILL_EG_STEP 0xC00000     // from Engram layer j to j + 1, of eg0 and eg1
#define TF_DS_FILL_BYTES1 0x5930000     // rank 1's mapping ends here
#define TF_DS_FILL_OWN0_OFF 0x5930000   // fp32 [2048, 5120]  rank 0's partial
#define TF_DS_FILL_EG0_OFF 0x8130000    // bf16 [2][2048, 3072]  rank 0's columns (the first 3072)
#define TF_DS_FILL_EMB_OFF 0x9930000    // bf16 [2048, 5120]
#define TF_DS_FILL_BYTES 0xAD30000

// a fault's `at`
#define TF_DS_FILL_AT_XF 16
#define TF_DS_FILL_AT_OWN0 17
#define TF_DS_FILL_AT_OWN1 18
#define TF_DS_FILL_AT_EMB 19
#define TF_DS_FILL_AT_EG0 20
#define TF_DS_FILL_AT_EG1 21
#define TF_DS_FILL_AT_BACK 22

// TF_DS_FILL_DESC_OFF: the chunk.

// Written by each rank's host while nothing of the chunk before touches the slab; epoch last
typedef struct {
    uint32_t epoch;
    uint32_t rows, parts;
    uint32_t slot;         // the stream's rings and raw stores
    uint64_t base;         // its extent in the pools, positions; even
    uint64_t start;        // the chunk's first position in the stream; even
    uint64_t replay;       // the first position the decoder's layers run on
    uint32_t back_first;   // the first row at or past replay (rows: none)
    uint32_t back_count;   // rows from it on, 0 to 128
    uint32_t cut[TF_DS_FILL_PARTS + 1]; // part p: rows cut[p] .. cut[p + 1] - 1
    uint32_t engram;       // 2, or 0: a test without Engram's rows
    uint32_t pad0;
} tf_ds_fill_chunk;

#if defined(__cplusplus)
static_assert(sizeof(tf_ds_fill_chunk) == 72 && offsetof(tf_ds_fill_chunk, cut) == 48, "fill chunk");
static_assert(TF_DS_FILL_DESC_OFF == TF_DS_CARD_DESC_OFF && offsetof(tf_ds_card_slab_desc, epoch) == 0, "the epoch's place");
#endif
#endif
