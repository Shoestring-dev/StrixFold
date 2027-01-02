// route.cu's argument structs and launch geometry, plain C, R = 1..16 rows. README.md, "Router, shared expert, head".
#ifndef TF_DS_CARD_ROUTE_H
#define TF_DS_CARD_ROUTE_H
#include <stdint.h>

#if defined(__CUDACC__)
#define TF_DS_CARD_ROUTE_FN static inline __host__ __device__
#else
#define TF_DS_CARD_ROUTE_FN static inline
#endif

#define TF_DS_CARD_ROUTE_ROWS 16 // the most rows of a launch
#define TF_DS_CARD_ROUTE_NE 384  // the experts gate_route is built for
#define TF_DS_CARD_ROUTE_D 5120

TF_DS_CARD_ROUTE_FN int tf_ds_card_aligned(uint64_t addresses, uint64_t to) { return (addresses & (to - 1)) == 0; }

// ---- the router: gate_route is the logits x . w^T and the routing in one launch ----
typedef struct {
    uint64_t x;       // bf16 [R, xs]    the ffn's input rows, 16-byte aligned (xs a multiple of 8)
    uint64_t w;       // fp16 [384, 5120] gate weight as stored, 16-byte aligned
    uint64_t bias;    // fp32 [384]
    uint64_t pick;    // int32 [R, slots]
    uint64_t wts;     // fp32 [R, slots]
    uint64_t scratch; // TF_DS_CARD_GATE_SCRATCH(R) bytes, 16-byte aligned; its first 64 bytes zero at rest
    int64_t xs;       // elements between rows of x
    float scale;      // 1.5
    int32_t shared_id, rows, topk, slots, pad0; // topk <= slots <= 32
} tf_ds_card_gate_route_args;
TF_DS_CARD_ROUTE_FN int tf_ds_card_gate_route_ok(const tf_ds_card_gate_route_args* a) {
    return tf_ds_card_aligned(a->x | a->w | a->scratch, 16) && tf_ds_card_aligned(a->bias | a->pick | a->wts, 4) &&
           a->xs >= TF_DS_CARD_ROUTE_D && a->xs % 8 == 0 &&
           a->rows >= 1 && a->rows <= TF_DS_CARD_ROUTE_ROWS && a->topk >= 1 && a->topk <= a->slots && a->slots <= 32;
}
#define TF_DS_CARD_GATE_SCRATCH(rows) (64 + (uint64_t)(rows) * 20 * TF_DS_CARD_ROUTE_NE * 4)
#define TF_DS_CARD_GATE_ROUTE_BLOCK 128
TF_DS_CARD_ROUTE_FN void tf_ds_card_gate_route_grid(int rows, uint32_t* gx, uint32_t* gy) {
    (void)rows;
    *gx = 24; // 16 experts a block
    *gy = 10; // 2 of the 20 256-wide chunks a block
}

// The two-launch form: gate_parts's chunk sums s [R, 20, 384], then route_parts on s [R, kc, ne] (kc 0: logits [R, ne])
typedef struct {
    uint64_t x, w, s;
    int64_t xs;
    int32_t rows, pad0;
} tf_ds_card_gate_parts_args;
TF_DS_CARD_ROUTE_FN int tf_ds_card_gate_parts_ok(const tf_ds_card_gate_parts_args* a) {
    return tf_ds_card_aligned(a->x | a->w | a->s, 16) && a->xs >= TF_DS_CARD_ROUTE_D && a->xs % 8 == 0 && a->rows >= 1;
}
#define TF_DS_CARD_GATE_PARTS_BLOCK 128
#define TF_DS_CARD_GATE_PARTS_GX 24
#define TF_DS_CARD_GATE_PARTS_GY 10
// The faster form without the iGPUs' bits: gate_logits, lg fp32 [R, 384], grid (384, ceil(R / 4)); route_parts, kc 0
typedef struct {
    uint64_t x, w, lg; // x bf16 [R, xs] and w fp16 [384, 5120], 16-byte aligned
    int64_t xs;        // elements between rows, a multiple of 8
    int32_t rows, pad0;
} tf_ds_card_gate_logits_args;
TF_DS_CARD_ROUTE_FN int tf_ds_card_gate_logits_ok(const tf_ds_card_gate_logits_args* a) {
    return tf_ds_card_aligned(a->x | a->w, 16) && tf_ds_card_aligned(a->lg, 4) && a->xs >= TF_DS_CARD_ROUTE_D && a->xs % 8 == 0 && a->rows >= 1;
}
#define TF_DS_CARD_GATE_LOGITS_BLOCK 128
typedef struct {
    uint64_t s, bias, pick, wts;
    float scale;
    int32_t shared_id, ne, topk, slots, kc;
} tf_ds_card_route_parts_args;
TF_DS_CARD_ROUTE_FN int tf_ds_card_route_parts_ok(const tf_ds_card_route_parts_args* a) {
    return tf_ds_card_aligned(a->s, 16) && tf_ds_card_aligned(a->bias | a->pick | a->wts, 4) && a->ne >= 1 && a->ne <= 512 &&
           a->topk >= 1 && a->topk <= a->ne && a->topk <= a->slots && a->slots <= 256 && a->kc >= 0;
}
#define TF_DS_CARD_ROUTE_PARTS_BLOCK 256

// ---- the shared expert's activation: silu(min(g, limit)) * clamp(u, -limit, limit); limit <= 0: no clamps ----
typedef struct {
    uint64_t g, u;   // fp32 [R, ld]: w1's and w3's finished outputs (after svh)
    uint64_t suh;    // fp16 [width]: w2's
    uint64_t h;
    int64_t ld, ldh; // elements
    int32_t rows, width;
    float limit;     // config swiglu_limit
    int32_t pad0;
} tf_ds_card_swiglu_args;
TF_DS_CARD_ROUTE_FN int tf_ds_card_swiglu_rot_ok(const tf_ds_card_swiglu_args* a) {
    return tf_ds_card_aligned(a->g | a->u, 16) && tf_ds_card_aligned(a->h | a->suh, 8) && a->ld % 4 == 0 && a->ldh % 4 == 0 &&
           a->ld >= a->width && a->ldh >= a->width && a->width >= 128 && a->width % 128 == 0 && a->rows >= 1;
}
#define TF_DS_CARD_SWIGLU_BLOCK 128
TF_DS_CARD_ROUTE_FN uint32_t tf_ds_card_swiglu_rot_grid(int rows, int width) { return (uint32_t)((rows * (width / 128) + 3) / 4); }
TF_DS_CARD_ROUTE_FN uint32_t tf_ds_card_swiglu_grid(int rows, int width) { return (uint32_t)(((int64_t)rows * width + 127) / 128); }

// moe_add: o = (r0 + s0) + (r1 + s1) in fp32, a null address left out, then bf16 unless F32 is set
typedef struct {
    uint64_t r0, s0, r1, s1, out; // 16-byte aligned
    int64_t n;                    // a multiple of 4
    int32_t flags, pad0;
} tf_ds_card_moe_add_args;
TF_DS_CARD_ROUTE_FN int tf_ds_card_moe_add_ok(const tf_ds_card_moe_add_args* a) {
    return tf_ds_card_aligned(a->r0 | a->s0 | a->r1 | a->s1 | a->out, 16) && a->n % 4 == 0;
}
#define TF_DS_CARD_MOE_ADD_F32 1
#define TF_DS_CARD_MOE_ADD_BLOCK 128
TF_DS_CARD_ROUTE_FN uint32_t tf_ds_card_moe_add_grid(int64_t n) { return (uint32_t)((n / 4 + 127) / 128); }

// ---- the head: logits fp32 [R, ld], both vocabulary halves in one row ----
#define TF_DS_CARD_HEAD_TILE 4096
#define TF_DS_CARD_HEAD_WANT 64 // the most candidates
typedef struct {
    uint64_t logits, out, scratch; // scratch: TF_DS_CARD_ARGMAX_SCRATCH(R) bytes, 8-byte aligned, zero at rest
    int64_t ld;
    int32_t n, rows;
} tf_ds_card_head_argmax_args;
TF_DS_CARD_ROUTE_FN int tf_ds_card_head_argmax_ok(const tf_ds_card_head_argmax_args* a) {
    return tf_ds_card_aligned(a->logits | a->out, 4) && tf_ds_card_aligned(a->scratch, 8) && a->n >= 1 && a->ld >= a->n && a->rows >= 1;
}
#define TF_DS_CARD_ARGMAX_SCRATCH(rows) ((uint64_t)(rows) * 16)
#define TF_DS_CARD_HEAD_ARGMAX_BLOCK 256
typedef struct {
    uint64_t logits, out, scratch; // scratch: TF_DS_CARD_TOPK_SCRATCH(R, n) bytes, 8-byte aligned, zero at rest
    int64_t ld, stride;            // floats; bytes (528 at want 64), a multiple of 8; out 8-byte aligned
    int32_t n, rows, want, first;  // n at most 131072 (32 tiles); first: the row holds vocabulary index 0
} tf_ds_card_head_topk_args;
TF_DS_CARD_ROUTE_FN int tf_ds_card_head_topk_ok(const tf_ds_card_head_topk_args* a) {
    return tf_ds_card_aligned(a->logits, 4) && tf_ds_card_aligned(a->out | a->scratch, 8) && a->stride % 8 == 0 && a->n >= 1 && a->n <= 131072 &&
           a->ld >= a->n && a->rows >= 1 && a->want >= 1 && a->want <= TF_DS_CARD_HEAD_WANT && a->stride >= 8 + 8 * (int64_t)a->want;
}
#define TF_DS_CARD_TOPK_SCRATCH(rows, n) \
    ((uint64_t)(rows) * (16 + (((uint64_t)(n) + TF_DS_CARD_HEAD_TILE - 1) / TF_DS_CARD_HEAD_TILE) * TF_DS_CARD_HEAD_WANT * 8))
#define TF_DS_CARD_HEAD_TOPK_BLOCK 1024
// head_finite: out uint32 [1], zero at rest: 2^31 - (r * 2^17 + column) of the first NaN or infinite logit
typedef struct {
    uint64_t logits, out;
    int64_t ld;
    int32_t n, rows;
} tf_ds_card_head_finite_args;
TF_DS_CARD_ROUTE_FN int tf_ds_card_head_finite_ok(const tf_ds_card_head_finite_args* a) {
    return tf_ds_card_aligned(a->logits | a->out, 4) && a->n >= 1 && a->n <= 131072 && a->ld >= a->n && a->rows >= 1 && a->rows <= 16;
}
#define TF_DS_CARD_HEAD_FINITE_BLOCK 256
// the three head kernels' grid: (tiles, rows)
TF_DS_CARD_ROUTE_FN uint32_t tf_ds_card_head_tiles(int n) { return (uint32_t)((n + TF_DS_CARD_HEAD_TILE - 1) / TF_DS_CARD_HEAD_TILE); }

#endif
