// index.cu's argument structs. README.md, "The index": which kernels a layer launches, their grids, fields and limits
#ifndef TF_DS_CARD_INDEX_ABI_H
#define TF_DS_CARD_INDEX_ABI_H
#include <stdint.h>

#define TF_DS_CARD_INDEX_TILE 64     // keys a tile (tmax)
#define TF_DS_CARD_INDEX_CB 8        // keys a candidate block (bmax, cblk)
#define TF_DS_CARD_INDEX_K 512       // ids a row
#define TF_DS_CARD_INDEX_POOL 2048   // blocks of the candidate pool
#define TF_DS_CARD_INDEX_N_MAX 2097152 // keys a row at most
#define TF_DS_CARD_INDEX_RB 8        // rows a block at most

#if defined(__CUDACC__)
#define TF_DS_CARD_INDEX_FN static inline __host__ __device__
#else
#define TF_DS_CARD_INDEX_FN static inline
#endif

// index_score_t4 / _t2 and index_cand; nt = ceil(n / 64), rows of whole tiles; q, score, tmax, bmax: 16-byte aligned
typedef struct {
    uint64_t q, k, ks, w, vis, base, out, tmax, bmax, cblk, err; // err: int32 [1] or 0, set when a q is no fp4_qd output
    int32_t rows, n, rb, pad0; // rb: rows a block scores
} tf_ds_card_index_args; // 104 B

// index_select: the k best visible keys' columns ascending, then -1; with pool also the 2048 best blocks; scores finite
typedef struct {
    uint64_t score, tmax, bmax, vis, cblk, out, pool;
    int32_t rows, n, k, pad0;
} tf_ds_card_index_select_args; // 72 B

#if defined(__cplusplus)
static_assert(sizeof(tf_ds_card_index_args) == 104 && sizeof(tf_ds_card_index_select_args) == 72, "index args");
#endif

// 1 if the limits hold, else 0: do not launch. rb_max: 8 for index_score_t4, 4 for _t2, 0 for index_cand (reads no rb)
TF_DS_CARD_INDEX_FN int tf_ds_card_index_ok(const tf_ds_card_index_args* a, int32_t rb_max) {
    if (a->rows < 1 || a->n < 1 || a->n > TF_DS_CARD_INDEX_N_MAX) return 0;
    if (rb_max ? a->rb < 1 || a->rb > rb_max : !a->cblk) return 0;
    return (a->q | a->out | a->tmax | a->bmax) % 16 == 0 && (a->k | a->vis | a->base) % 8 == 0 && (a->ks | a->cblk | a->err) % 4 == 0 && a->w % 2 == 0;
}
TF_DS_CARD_INDEX_FN int tf_ds_card_index_select_ok(const tf_ds_card_index_select_args* a) { // cblk's order: README.md
    if (a->rows < 1 || a->n < 1 || a->n > TF_DS_CARD_INDEX_N_MAX || a->k != TF_DS_CARD_INDEX_K || (a->pool && !a->bmax)) return 0;
    return (a->score | a->tmax | a->bmax) % 16 == 0 && (a->vis | a->out) % 8 == 0 && (a->cblk | a->pool) % 4 == 0;
}

// Blocks and grids: README.md, "The index"; any grid x >= 1 gives the same bits.
#endif
