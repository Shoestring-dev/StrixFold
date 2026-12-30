// mix.cu's argument structs and launch geometry, plain C. README.md, "Residual state": order, overlap, alignment.
#ifndef TF_DS_CARD_MIX_ABI_H
#define TF_DS_CARD_MIX_ABI_H
#include <stdint.h>

#define TF_DS_CARD_MIX_BLOCK 256   // threads a block, every kernel here
#define TF_DS_CARD_MIX_ROWS 16     // most rows of a launch
#define TF_DS_CARD_HC_PART_BYTES(rows) ((uint64_t)(rows) * 40 * 32 * 4)   // part: scratch, as the HIP kernels'
#define TF_DS_CARD_HC_CNT_BYTES 128 // cnt: scratch, zeroed once when allocated; every launch leaves it zero

typedef struct {
    uint64_t x;            // bf16 [R, 4, D]  the streams
    uint64_t xo;           // bf16 [R, 4, D]  the posted streams (hc_row, hc_post: may be x)
    uint64_t g[4];         // fp32 [R, D]     the partials, np of them
    uint64_t post, comb;   // fp32 [R, 4], [R, 4, 4]: read by the post, then overwritten with this site's
    uint64_t fn;           // fp32 [24, 4 D]  hc_*_fn
    uint64_t scale, base;  // fp32 [3], [24]  hc_*_scale, hc_*_base
    uint64_t pre_in;       // fp32 [R, 4]     the site before's pre: collapses the streams
    uint64_t pre_out;      // fp32 [R, 4]     this site's pre, for the next site (not pre_in)
    uint64_t nw;           // bf16 [D]        the norm's weight
    uint64_t out;          // bf16 [R, D]     the sublayer's input row
    uint64_t rot_s[4];     // fp16 [D]        an EXL3 layer's suh, or 0
    uint64_t rot_o[4];     // fp16 [R, D]     out rotated for it (as _hc_finish_s NROT)
    uint64_t tap;          // bf16 [R, tap_ld] the streams' mean (a DSpark tap), or 0
    uint64_t part, cnt;    // scratch: HC_PART_BYTES(rows), HC_CNT_BYTES
    int64_t tap_ld;        // elements
    float eps, hc_eps;     // 1e-20, 1e-6
    int32_t rows, np, iters, pad0; // iters 20
} tf_ds_card_hc_args;

// rmsnorm: x [R, xs] bf16 -> out [R, os] bf16, d a multiple of 128 up to 5120; with rot_s its rotations too. grid R.
typedef struct {
    uint64_t x, w, out;
    uint64_t rot_s[2], rot_o[2]; // fp16 [d], [R, d], or 0
    int64_t xs, os;              // elements
    float eps;
    int32_t rows, d, pad0;
} tf_ds_card_rmsnorm_args;

// embed_init: h [R, 4, D] = the token's row in every stream, pre [R, 4] = 1, 0, 0, 0; emb may be host-mapped
typedef struct {
    uint64_t emb, ids, h, pre; // bf16 [V, D], int64 [R], bf16, fp32
    int32_t rows, pad0;
} tf_ds_card_embed_args;

// tap: out [R, ld] = the mean of the 4 streams; collapse: out [R, ld] = sum_j pre[j] h_j. grid hc_post_grid.
typedef struct {
    uint64_t h, pre, out; // bf16 [R, 4, D], fp32 [R, 4] (collapse), bf16
    int64_t ld;
    int32_t rows, pad0;
} tf_ds_card_collapse_args;

// engram_gate: h [R, 4, D], kv [R, 5 D], qk [4, D] -> out [R, 4, D] (may be h); np > 0: the pending post first; grid R
typedef struct {
    uint64_t h, kv, qk, out;
    uint64_t g[4], post, comb;
    float eps;
    int32_t rows, np, pad0;
} tf_ds_card_engram_args;

// Launch geometry: grid.x (grid.y = grid.z = 1).
#define TF_DS_CARD_HC_RB 8
static inline uint32_t tf_ds_card_hc_coef_grid(int32_t rows) { return (uint32_t)((rows + TF_DS_CARD_HC_RB - 1) / TF_DS_CARD_HC_RB) * 40u; }
static inline uint32_t tf_ds_card_hc_site_grid(int32_t rows) { return tf_ds_card_hc_coef_grid(rows) + 5u * (uint32_t)rows; }
static inline uint32_t tf_ds_card_hc_row_grid(int32_t rows) { return 5u * (uint32_t)rows; }
// hc_post, embed_init, tap, collapse
static inline uint32_t tf_ds_card_hc_post_grid(int32_t rows) { return 5u * (uint32_t)rows; }

// 1 when the arguments keep README.md's limits (rows, np, alignment, strides), else 0; fields a kernel does not read: 0
static inline int tf_ds_card_mix_rows_ok(int32_t rows) { return rows >= 1 && rows <= TF_DS_CARD_MIX_ROWS; }
static inline int tf_ds_card_mix_np_ok(const uint64_t* g, int32_t np) {
    int32_t i;
    if (np < 0 || np > 4) return 0;
    for (i = 0; i < np; ++i)
        if (!g[i] || g[i] % 16) return 0;
    return 1;
}
static inline int tf_ds_card_hc_ok(const tf_ds_card_hc_args* a) {
    int i;
    for (i = 0; i < 4; ++i)
        if (a->rot_s[i] % 8 || a->rot_o[i] % 2) return 0;
    return tf_ds_card_mix_rows_ok(a->rows) && tf_ds_card_mix_np_ok(a->g, a->np) && a->fn % 16 == 0
        && (a->x | a->xo | a->nw | a->out | a->tap) % 8 == 0
        && (a->post | a->comb | a->scale | a->base | a->pre_in | a->pre_out | a->part | a->cnt) % 4 == 0
        && (!a->tap || (a->tap_ld >= 5120 && a->tap_ld % 4 == 0));
}
static inline int tf_ds_card_rmsnorm_ok(const tf_ds_card_rmsnorm_args* a) {
    return tf_ds_card_mix_rows_ok(a->rows) && a->d >= 128 && a->d <= 5120 && a->d % 128 == 0
        && a->xs >= a->d && a->xs % 4 == 0 && a->os >= a->d && a->os % 4 == 0
        && (a->x | a->w | a->out | a->rot_s[0] | a->rot_s[1]) % 8 == 0 && (a->rot_o[0] | a->rot_o[1]) % 2 == 0;
}
static inline int tf_ds_card_embed_ok(const tf_ds_card_embed_args* a) {
    return tf_ds_card_mix_rows_ok(a->rows) && (a->emb | a->ids | a->h) % 8 == 0 && a->pre % 4 == 0;
}
static inline int tf_ds_card_collapse_ok(const tf_ds_card_collapse_args* a) { // tap too
    return tf_ds_card_mix_rows_ok(a->rows) && (a->h | a->out) % 8 == 0 && a->pre % 4 == 0 && a->ld >= 5120 && a->ld % 4 == 0;
}
static inline int tf_ds_card_engram_ok(const tf_ds_card_engram_args* a) {
    return tf_ds_card_mix_rows_ok(a->rows) && tf_ds_card_mix_np_ok(a->g, a->np) && a->qk % 16 == 0
        && (a->h | a->kv | a->out) % 8 == 0 && (a->post | a->comb) % 4 == 0;
}

#endif
