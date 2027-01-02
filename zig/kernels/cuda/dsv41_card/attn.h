// attn.cu's argument structs and launch shapes, plain C; order, fields and limits: README.md, "Attention"
#ifndef TF_DS_CARD_ATTN_H
#define TF_DS_CARD_ATTN_H
#include <stdint.h>

#ifdef __CUDACC__
#define TF_DS_CARD_FN static inline __host__ __device__
#else
#define TF_DS_CARD_FN static inline
#endif

typedef struct { uint32_t x, y, z, threads; } tf_ds_card_grid; // grid, and block (threads, 1, 1)

// attn_score, then attn_value, the same values. What ring_size must be: README.md, "Two launches at once"
typedef struct {
    uint64_t q, ring, codes, scales, idx, pos, rbase, cbase, sink, scores, out, cos, sin, suh, xh; // scores: attn_scratch bytes
    int32_t rows, heads, ring_size, n_idx, gh, flags; // flags 1: the inverse RoPE in out, wo_a's rotated input in xh
    float scale;
    int32_t pad0;
} tf_ds_card_attn_args;

// q_kv_norm: q's norm and up to two rotated copies; the window KV's norm, RoPE and FP8 into the ring's row slots[r]
typedef struct {
    uint64_t x, w, out, s0, h0, s1, h1;
    uint64_t y, wk, cos, sin, pos, kout, ring, slots;
    int32_t xs, rows;
    float eps;
    int32_t pad0;
} tf_ds_card_q_kv_norm_args;

// kv_store: [ratio 2: scatter, gather, compress2,] RMSNorm, RoPE, FP4 store; a row with an open pair writes too
typedef struct {
    uint64_t kv, gate, raw_kv, raw_score, rslot, gi;
    uint64_t w, lat, cos, sin, gpos, codes, scales, target;
    int32_t rows, d, flags; // flags 2: ratio 2; d 512 the compressed pool, 128 the index keys
    float eps;
} tf_ds_card_kv_store_args;

// rope_qd: x bf16 [rows, 32, 128], RoPE of the last 64 values, then FP4 quantize-dequantize by 32 into out (may be x)
typedef struct {
    uint64_t x, out, cos, sin, pos;
    int32_t rows, pad0;
} tf_ds_card_rope_qd_args;

// rope_heads: field for field tf_ds_aux_rope_heads_args; x bf16 [rows, h, hd] in place, flags 1: inverse
typedef struct {
    uint64_t x, cos, sin, pos;
    int32_t rows, h, hd, rd, flags, pad0;
} tf_ds_card_rope_heads_args;

// 1 if the limits hold, else 0: do not launch. span: a stream's last position - its first + 1, the most of any stream,
TF_DS_CARD_FN int32_t tf_ds_card_attn_args_ok(const tf_ds_card_attn_args* a, int32_t span) { // over all launches that may overlap
    if (a->rows <= 0 || a->heads <= 0 || a->heads % 32 || a->n_idx < 0 || a->n_idx > 512) return 0;
    if (span <= 0 || a->ring_size < 128 || a->ring_size - 127 < span) return 0;
    if ((a->q | a->ring | a->scores) % 16 || (a->pos | a->rbase | a->out) % 8 || a->sink % 4) return 0;
    if (a->n_idx && (a->codes % 16 || (a->idx | a->cbase) % 8)) return 0;
    return !(a->flags & 1) || (a->gh > 0 && a->heads % a->gh == 0 && (a->cos | a->sin | a->suh | a->xh) % 8 == 0);
}
TF_DS_CARD_FN int32_t tf_ds_card_q_kv_norm_args_ok(const tf_ds_card_q_kv_norm_args* a) {
    return a->rows > 0 && a->xs >= 1280 && a->xs % 4 == 0 && (!a->s1 || a->h1) &&
           (a->x | a->w | a->out | a->s0 | a->h0 | a->s1 | a->h1 | a->y | a->wk | a->cos | a->sin | a->pos | a->kout | a->ring | a->slots) % 8 == 0;
}
TF_DS_CARD_FN int32_t tf_ds_card_kv_store_args_ok(const tf_ds_card_kv_store_args* a) {
    if (a->rows <= 0 || (a->d != 512 && a->d != 128) || a->codes % 4) return 0;
    if ((a->w | a->lat | a->cos | a->sin | a->gpos | a->target) % 8) return 0;
    if (!(a->flags & 2)) return a->kv % 8 == 0;
    return a->gate && a->raw_kv && a->raw_score && (a->kv | a->gate | a->raw_kv | a->raw_score) % 16 == 0 && (a->rslot | a->gi) % 8 == 0;
}
TF_DS_CARD_FN int32_t tf_ds_card_rope_qd_args_ok(const tf_ds_card_rope_qd_args* a) {
    return a->rows > 0 && (a->x | a->out | a->cos | a->sin | a->pos) % 8 == 0;
}
TF_DS_CARD_FN int32_t tf_ds_card_rope_heads_args_ok(const tf_ds_card_rope_heads_args* a) {
    return a->rows > 0 && a->h > 0 && a->rd > 0 && a->rd % 8 == 0 && a->hd >= a->rd && a->hd % 8 == 0 && a->x % 16 == 0 &&
           (a->cos | a->sin) % 4 == 0 && a->pos % 8 == 0;
}
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_attn_score_grid(int32_t rows, int32_t heads, int32_t n_idx) {
    tf_ds_card_grid g = {(uint32_t)rows, (uint32_t)heads / 32, 4 + ((uint32_t)n_idx + 31) / 32, 256};
    return g;
}
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_attn_value_grid(int32_t rows, int32_t heads) {
    tf_ds_card_grid g = {(uint32_t)rows, (uint32_t)heads / 16, 4, 256};
    return g;
}
// Bytes of the scratch `scores`, enough for any n_idx.
TF_DS_CARD_FN uint64_t tf_ds_card_attn_scratch(int32_t rows, int32_t heads) { return (uint64_t)rows * heads * 1440; }
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_q_kv_norm_grid(int32_t rows) {
    tf_ds_card_grid g = {(uint32_t)rows, 2, 1, 320};
    return g;
}
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_kv_store_grid(int32_t rows, int32_t d) {
    tf_ds_card_grid g = {(uint32_t)rows, 1, 1, (uint32_t)d / 4};
    return g;
}
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_rope_qd_grid(int32_t rows) {
    tf_ds_card_grid g = {(uint32_t)rows, 4, 1, 256};
    return g;
}
TF_DS_CARD_FN tf_ds_card_grid tf_ds_card_rope_heads_grid(int32_t rows, int32_t h, int32_t rd) {
    tf_ds_card_grid g = {(uint32_t)(((uint64_t)rows * h * rd / 8 + 255) / 256), 1, 1, 256};
    return g;
}

#ifdef __cplusplus
static_assert(sizeof(tf_ds_card_attn_args) == 152, "tf_ds_card_attn_args");
static_assert(sizeof(tf_ds_card_q_kv_norm_args) == 136, "tf_ds_card_q_kv_norm_args");
static_assert(sizeof(tf_ds_card_kv_store_args) == 128, "tf_ds_card_kv_store_args");
static_assert(sizeof(tf_ds_card_rope_qd_args) == 48, "tf_ds_card_rope_qd_args");
static_assert(sizeof(tf_ds_card_rope_heads_args) == 56, "tf_ds_card_rope_heads_args");
#endif
#endif
