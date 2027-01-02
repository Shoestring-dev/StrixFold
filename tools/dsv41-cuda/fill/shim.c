/* fill.h's inline functions for fill.py (ctypes): the grids and limits under test are the header's own. */
#include "../../../zig/kernels/cuda/dsv41_card/fill.h"
#define G(name, sig, call) void s_##name sig { *o = tf_ds_card_##name call; }
G(fill_mix_grid, (tf_ds_card_grid* o, int r), (r))
G(fill_mix0_grid, (tf_ds_card_grid* o, int r), (r))
G(fill_finish_grid, (tf_ds_card_grid* o, int r), (r))
G(fill_compress_grid, (tf_ds_card_grid* o, int r), (r))
G(fill_engram_rot_grid, (tf_ds_card_grid* o, int r), (r))
G(fill_ring_grid, (tf_ds_card_grid* o, int r), (r))
G(fill_attn_grid, (tf_ds_card_grid* o, int r, int h), (r, h))
G(q_kv_norm_grid, (tf_ds_card_grid* o, int r), (r))
G(kv_store_grid, (tf_ds_card_grid* o, int r, int d), (r, d))
G(rope_qd_grid, (tf_ds_card_grid* o, int r), (r))
#define OK(name) int s_##name(const tf_ds_card_##name##_args* a) { return tf_ds_card_##name##_ok(a); }
OK(fill_mix) OK(fill_finish) OK(fill_compress) OK(fill_attn) OK(fill_ring) OK(fill_engram_rot)
tf_ds_exl3_glayer* s_gemm_add(tf_ds_exl3_gargs* a, int* grid, int M, int K, int KW, int N, int K2, uint64_t T, uint64_t svh, uint64_t xh, int64_t ldx,
                              uint64_t y, int64_t ldy, int dt) {
    return tf_ds_card_fill_gemm_add(a, grid, M, K, KW, N, K2, T, svh, xh, ldx, y, ldy, dt);
}
void s_rot_add(tf_ds_exl3_rargs* a, int* w, int M, int K, uint64_t x, int64_t ldx, int dt, uint64_t suh, uint64_t xh) {
    tf_ds_card_fill_rot_add(a, w, M, K, x, ldx, dt, suh, xh);
}
