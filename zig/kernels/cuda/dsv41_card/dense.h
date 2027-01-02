// The dense EXL3 linears of a decode round: structs, plans and launch geometry. README.md, "Dense linears": limits.
#ifndef TF_DS_CARD_DENSE_H
#define TF_DS_CARD_DENSE_H

#include "../../hip/dsv41/abi.h"

#define TF_DS_CARD_F16 0
#define TF_DS_CARD_BF16 1
#define TF_DS_CARD_F32 2
#define TF_DS_CARD_PAIR_CTL 66
#define TF_DS_CARD_DENSE_ROWS 16 // the most rows a launch takes

// glinear_pair's args: tf_ds_exl3_gargs with room for wo_a's eight slices and wo_b.
#define TF_DS_CARD_PAIR_MAX 9
typedef struct {
    tf_ds_exl3_glayer l[TF_DS_CARD_PAIR_MAX];
    int32_t n;
    int32_t M;
    int32_t discard;
    int32_t pad0;
} tf_ds_card_pair_args;
TF_DS_ASSERT(sizeof(tf_ds_card_pair_args) == 1600, "tf_ds_card_pair_args size");

#if defined(__CUDACC__)
#define TF_DS_CARD_FN static inline __host__ __device__
#else
#define TF_DS_CARD_FN static inline
#endif

// K splits, from the shape alone: >= 16 k tiles a split (8 for small tensors), at most 16 splits and 2,048 blocks
TF_DS_CARD_FN int tf_ds_card_dense_sk(int K, int N) {
    int sk = 1;
    const int nb = N / 128, kt = K / 16;
    while (sk < 16) {
        const int n = 2 * sk, steps = kt / n;
        if (kt % n != 0 || !((steps >= 16 && nb * n <= 2048) || (steps >= 8 && n <= 8 && nb * n <= 256))) break;
        sk = n;
    }
    return sk;
}

// Threads of a glinear block, its dynamic shared memory in bytes, and the blocks one layer adds to the grid.
#define TF_DS_CARD_DENSE_BLOCK 128
TF_DS_CARD_FN int tf_ds_card_dense_smem(int M) { return M * 128 * 4; }
TF_DS_CARD_FN int tf_ds_card_dense_blocks(int K, int N) { return N / 128 * tf_ds_card_dense_sk(K, N); }
// fp32 values of Z a layer needs at M rows.
TF_DS_CARD_FN int64_t tf_ds_card_dense_z_floats(int K, int N, int M) {
    const int sk = tf_ds_card_dense_sk(K, N);
    return sk > 1 ? (int64_t)sk * M * N : 0;
}

// The guards (Limits, above).
#define TF_DS_CARD_REFUSED (-(1 << 30)) // a grid no launch accepts, also after further adds and rot_many's / 4
TF_DS_CARD_FN int tf_ds_card_wide(int dt) { return dt == TF_DS_CARD_F32 ? 16 : 8; } // bytes of four values
TF_DS_CARD_FN int tf_ds_card_rot_layer_ok(int M, int K, uint64_t x, int64_t ldx, int x_dtype, uint64_t suh, uint64_t xh) {
    return M >= 1 && M <= TF_DS_CARD_DENSE_ROWS && K > 0 && K % 128 == 0 && x % tf_ds_card_wide(x_dtype) == 0 &&
           (M == 1 || ldx % 4 == 0) && suh % 8 == 0 && xh % 8 == 0;
}
TF_DS_CARD_FN int tf_ds_card_glayer_ok(const tf_ds_exl3_glayer* l, int M) {
    if (M < 1 || M > TF_DS_CARD_DENSE_ROWS || l->K <= 0 || l->K % 16 || l->N <= 0 || l->N % 128) return 0;
    if (l->SK < 1 || l->K / 16 % l->SK) return 0;
    if (l->T % 16 || l->xh % 4 || l->svh % 8 || l->bias % 8 || l->y % tf_ds_card_wide(l->y_dtype)) return 0;
    if (M > 1 && (l->ldx % 2 || l->ldy % 4)) return 0;
    if (l->SK > 1 && (!l->Z || l->Z % 128 || !l->counters || l->counters % 4)) return 0;
    if (l->rcos && (l->rhd <= 0 || l->rhd % 4 || l->rrd <= 0 || l->rrd % 4 || l->rrd > l->rhd)) return 0;
    if (l->rsuh && (l->rsuh % 8 || l->rxh % 8 || l->roff % 4 || (M > 1 && l->ldr % 4))) return 0;
    return 1;
}
TF_DS_CARD_FN int tf_ds_card_glinear_ok(const tf_ds_exl3_gargs* a) {
    if (a->n < 1 || a->n > TF_DS_EXL3_GMAX) return 0;
    for (int i = 0; i < a->n; ++i)
        if (!tf_ds_card_glayer_ok(&a->l[i], a->M) || a->l[i].stride_k != a->l[0].stride_k) return 0;
    return 1;
}
// Whether one launch can run a group and its reader: the writers rotate exactly the reader's rows, every column once
TF_DS_CARD_FN int tf_ds_card_pair_ok(const tf_ds_card_pair_args* a) {
    if (a->n < 2 || a->n > TF_DS_CARD_PAIR_MAX) return 0;
    const tf_ds_exl3_glayer* r = &a->l[a->n - 1];
    int cols = 0;
    for (int i = 0; i < a->n; ++i) {
        const tf_ds_exl3_glayer* w = &a->l[i];
        if (!tf_ds_card_glayer_ok(w, a->M) || w->stride_k != r->stride_k) return 0;
        if (w == r) break;
        if (w->SK < 2 || !w->rsuh || w->rxh != r->xh || (a->M > 1 && w->ldr != r->ldx)) return 0;
        if (w->roff < 0 || w->roff % 128 || w->roff + w->N > r->K) return 0;
        for (int j = 0; j < i; ++j)
            if (w->roff < a->l[j].roff + a->l[j].N && a->l[j].roff < w->roff + w->N) return 0;
        cols += w->N;
    }
    return cols == r->K && r->K / r->SK % 128 == 0 && r->SK <= TF_DS_CARD_PAIR_CTL - 2;
}

// Appends a layer at the launch's grid (from 0) and scratch so far; set the folds (bias, RoPE, rsuh) on the result
TF_DS_CARD_FN tf_ds_exl3_glayer* tf_ds_card_glayer_set(tf_ds_exl3_glayer* l, int* grid, uint64_t* z, int M, int K, int N,
                                                       int K2, uint64_t T, uint64_t svh, uint64_t xh, int64_t ldx,
                                                       uint64_t y, int64_t ldy, int y_dtype, uint64_t counters) {
    l->xh = xh; l->T = T; l->svh = svh; l->y = y; l->counters = counters;
    l->ldx = ldx; l->ldy = ldy; l->y_dtype = y_dtype;
    l->stride_k = 8 * 4 * (int64_t)K2;
    l->stride_nb = (int64_t)(K / 16) * 8 * 4 * K2;
    l->K = K; l->N = N; l->SK = tf_ds_card_dense_sk(K, N);
    l->first = *grid;
    if (l->SK > 1) { l->Z = *z; *z += (uint64_t)tf_ds_card_dense_z_floats(K, N, M) * 4; }
    *grid = *grid >= 0 && tf_ds_card_glayer_ok(l, M) ? *grid + N / 128 * l->SK : TF_DS_CARD_REFUSED;
    return l;
}
// A full launch: its last layer comes back as it is, the grid is refused, and n past the most makes `_ok` refuse it
TF_DS_CARD_FN tf_ds_exl3_glayer* tf_ds_card_glinear_add(tf_ds_exl3_gargs* a, int* grid, uint64_t* z, int M, int K, int N,
                                                        int K2, uint64_t T, uint64_t svh, uint64_t xh, int64_t ldx,
                                                        uint64_t y, int64_t ldy, int y_dtype, uint64_t counters) {
    a->M = M;
    a->discard = 1;
    if (a->n < 0 || a->n >= TF_DS_EXL3_GMAX) {
        a->n = TF_DS_EXL3_GMAX + 1;
        *grid = TF_DS_CARD_REFUSED;
        return &a->l[TF_DS_EXL3_GMAX - 1];
    }
    return tf_ds_card_glayer_set(&a->l[a->n++], grid, z, M, K, N, K2, T, svh, xh, ldx, y, ldy, y_dtype, counters);
}
// The same for a glinear_pair launch: the writers (their folds set), then the reader last.
TF_DS_CARD_FN tf_ds_exl3_glayer* tf_ds_card_pair_add(tf_ds_card_pair_args* a, int* grid, uint64_t* z, int M, int K, int N,
                                                     int K2, uint64_t T, uint64_t svh, uint64_t xh, int64_t ldx,
                                                     uint64_t y, int64_t ldy, int y_dtype, uint64_t counters) {
    a->M = M;
    a->discard = 1;
    if (a->n < 0 || a->n >= TF_DS_CARD_PAIR_MAX) {
        a->n = TF_DS_CARD_PAIR_MAX + 1;
        *grid = TF_DS_CARD_REFUSED;
        return &a->l[TF_DS_CARD_PAIR_MAX - 1];
    }
    return tf_ds_card_glayer_set(&a->l[a->n++], grid, z, M, K, N, K2, T, svh, xh, ldx, y, ldy, y_dtype, counters);
}

// Appends a layer to a rot_many launch: block 128, grid.x = (warps + 3) / 4; linears of one input and suh share its xh
TF_DS_CARD_FN void tf_ds_card_rot_add(tf_ds_exl3_rargs* a, int* warps, int M, int K, uint64_t x, int64_t ldx, int x_dtype,
                                      uint64_t suh, uint64_t xh) {
    a->M = M;
    if (a->n < 0 || a->n >= TF_DS_EXL3_GMAX) {
        a->n = TF_DS_EXL3_GMAX + 1;
        *warps = TF_DS_CARD_REFUSED;
        return;
    }
    tf_ds_exl3_rlayer* l = &a->l[a->n++];
    l->x = x; l->suh = suh; l->xh = xh; l->ldx = ldx; l->x_dtype = x_dtype; l->K = K;
    l->first = *warps;
    *warps = *warps >= 0 && tf_ds_card_rot_layer_ok(M, K, x, ldx, x_dtype, suh, xh) ? *warps + M * (K / 128) : TF_DS_CARD_REFUSED;
}

#endif
