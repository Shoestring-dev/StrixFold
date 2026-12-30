// The residual state of a prompt part on the card: the posted streams, the mixes, the collapse, the norm (PROMPT.md).

// Ports of aux_hc.hip's hc_mix_pf (fill_mix), hc_partial (fill_mix0) and hc_finish: the HIP kernels' order of sums.

#include "fill.h"
#include "mix.cuh"

// A block: 512 columns of all four streams, 8 rows; a (row, stream, mix) is one chain fma(x, fn, .) over them.

// Thread (warp w, stream s, row r): mixes 3 w .. 3 w + 2, so a warp reads four weight rows, each once for eight rows.
extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_fill_mix(const __grid_constant__ tf_ds_card_fill_mix_args a) {
    constexpr int PITCH = KB + 8;   // eight rows' loads of one column lie in different banks
    __shared__ __align__(16) uint16_t xs[4][RB][PITCH];
    const int tid = threadIdx.x, c = blockIdx.x % 10, r0 = blockIdx.x / 10 * RB;
    const uint64_t g[4] = {a.g[0], a.g[1], 0, 0};
    Quad q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int item = i * NT + tid, row = r0 + (item >> 7);
        if (row < a.rows) load_quad(g, a.np, a.x, row, c * KB + (item & 127) * 4, q[i]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int item = i * NT + tid, rl = item >> 7, row = r0 + rl, k = (item & 127) * 4;
        if (row >= a.rows) continue;
        float x[4][4], y[4], v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) unpack(q[i].x[j], x[j]);
        post_y(q[i], a.np, y);
        uint2 o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) o[s] = post_stream(load_coef(a.post, a.comb, row, s), y, x);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            *reinterpret_cast<uint2*>(gp<uint16_t>(a.xo) + (int64_t)row * WIDE + s * D + c * KB + k) = o[s];
            *reinterpret_cast<uint2*>(&xs[s][rl][k]) = o[s];
            unpack(o[s], x[s]);
        }
        const float* p = gp<const float>(a.pre_in) + (int64_t)row * 4;
        const float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
#pragma unroll
        for (int e = 0; e < 4; ++e) v[e] = fmaf(p3, x[3][e], fmaf(p2, x[2][e], fmaf(p0, x[0][e], p1 * x[1][e])));
        *reinterpret_cast<uint2*>(gp<uint16_t>(a.out) + (int64_t)row * D + c * KB + k) = pack(v);
    }
    __syncthreads();
    const int w = tid >> 5, s = (tid >> 3) & 3, r = tid & 7, row = r0 + r;
    if (row >= a.rows) return;
    const float4* fn = reinterpret_cast<const float4*>(gp<const float>(a.fn) + (int64_t)(3 * w) * WIDE + s * D + c * KB);
    const uint2* xr = reinterpret_cast<const uint2*>(xs[s][r]);
    float acc[3] = {0.f, 0.f, 0.f}, ss = 0.f;
    constexpr int AHEAD = 4;   // column quads whose weights are asked for together
#pragma unroll 1
    for (int k = 0; k < KB / 4; k += AHEAD) {
        float4 f[AHEAD][3];
#pragma unroll
        for (int u = 0; u < AHEAD; ++u)
#pragma unroll
            for (int m = 0; m < 3; ++m) f[u][m] = fn[k + u + m * (WIDE / 4)];
#pragma unroll
        for (int u = 0; u < AHEAD; ++u) {
            float x[4];
            unpack(xr[k + u], x);
#pragma unroll
            for (int m = 0; m < 3; ++m)
                acc[m] = fmaf(x[3], f[u][m].w, fmaf(x[2], f[u][m].z, fmaf(x[1], f[u][m].y, fmaf(x[0], f[u][m].x, acc[m]))));
            ss = fmaf(x[3], x[3], fmaf(x[2], x[2], fmaf(x[1], x[1], fmaf(x[0], x[0], ss))));
        }
    }
    float* pr = gp<float>(a.part) + ((int64_t)row * NB + s * 10 + c) * 32;
#pragma unroll
    for (int m = 0; m < 3; ++m) pr[3 * w + m] = acc[m];
    if (w == 0) pr[24] = ss;
}

// Nothing pending: blocks (512 columns of one stream, 8 rows), then a row's collapse in five blocks
extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_fill_mix0(const __grid_constant__ tf_ds_card_fill_mix_args a) {
    __shared__ __align__(16) float xs[RB][KB];
    __shared__ float ts[RB][24][4];
    tf_ds_card_hc_args h = {};
    h.x = a.x; h.fn = a.fn; h.part = a.part; h.pre_in = a.pre_in; h.out = a.out; h.rows = a.rows;
    const int nmix = (a.rows + RB - 1) / RB * NB, b = blockIdx.x;
    if (b < nmix) {
        mix_block(h, b / NB, b % NB, xs, ts);
    } else {
        chunk_block(h, (b - nmix) / NQ, (b - nmix) % NQ);
    }
}

// A row a block: the norm and its rotations, then one warp the coefficients
extern "C" __global__ __launch_bounds__(NT) void tf_ds_card_fill_finish(const __grid_constant__ tf_ds_card_fill_finish_args a) {
    __shared__ float sh[8];
    const int row = blockIdx.x;
    if (threadIdx.x < 32) {
        sinkhorn_row(a, row);
    }
    norm_row(a, row, sh);
}
