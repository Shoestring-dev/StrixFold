// The router's kernels: route.cu includes this once, after its helpers.
#pragma once
namespace {

// tri_kernels.py _exp_rr as aux.hip has it (Triton's backend fuses x log2(e) + 0.5)
__device__ __forceinline__ float exp_rr(float x) {
    if (x < -150.0f) x = -150.0f;
    else if (x > 100.0f) x = 100.0f;                          // a NaN stays one
    const float n = floorf(fmaf(x, 1.4426950408889634f, 0.5f));
    float r = fmaf(n, -0.693145751953125f, x);
    r = fmaf(n, -1.4286068203094172e-06f, r);
    float p = fmaf(r, (float)(1.0 / 5040.0), (float)(1.0 / 720.0));
    p = fmaf(p, r, (float)(1.0 / 120.0));
    p = fmaf(p, r, (float)(1.0 / 24.0));
    p = fmaf(p, r, (float)(1.0 / 6.0));
    p = fmaf(p, r, 0.5f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    return ldexpf(p, (int)n);
}

// sqrt(softplus(lg)) (tri_kernels.py _sqrt_softplus), within 4 u32; log1pf is libdevice's, as Triton for CUDA
__device__ __forceinline__ float sqrt_softplus(float lg) {
    if (lg < -16.0f) return exp_rr(0.5f * lg);
    return __fsqrt_rn(lg > 20.0f ? lg : log1pf(exp_rr(lg)));
}

__device__ __forceinline__ float xor_add(float v, int m) { return v + __shfl_xor_sync(0xffffffffu, v, m); }

// The chunk sums of 16 experts by CPB chunks for every row: a warp 4 experts, a lane 8 consecutive k; exact products
constexpr int CPB = KC / TF_DS_CARD_GATE_PARTS_GY;
// S [rows, 20, NE], each sum in the order of Triton's gfx1151 code; after every four rows done(r0) runs
template <class Done>
__device__ __forceinline__ void gate_tile(const uint16_t* x, int64_t xs, const uint16_t* w, float* S, int rows, Done done) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int e0 = blockIdx.x * 16 + warp * 4, c0 = blockIdx.y * CPB;
    float wv[CPB][4][8];
#pragma unroll
    for (int c = 0; c < CPB; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint4 q = *reinterpret_cast<const uint4*>(w + (int64_t)(e0 + e) * D + (c0 + c) * CHUNK + 8 * lane);
            const uint32_t u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wv[c][e][2 * j] = hf(u[j] & 0xffffu);
                wv[c][e][2 * j + 1] = hf(u[j] >> 16);
            }
        }
    // four rows' x at a time: their loads wait together
    for (int r0 = 0; r0 < rows; r0 += 4) {
        uint4 xq[4][CPB];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int c = 0; c < CPB; ++c)
                if (r0 + i < rows) xq[i][c] = *reinterpret_cast<const uint4*>(x + (r0 + i) * xs + (c0 + c) * CHUNK + 8 * lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (r0 + i >= rows) break;
#pragma unroll
            for (int c = 0; c < CPB; ++c) {
                const uint4 q = xq[i][c];
                const uint32_t u[4] = {q.x, q.y, q.z, q.w};
                float xv[8], s[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    xv[2 * j] = bf(u[j] & 0xffffu);
                    xv[2 * j + 1] = bf(u[j] >> 16);
                }
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float* v = wv[c][e];
                    const float a = fmaf(v[0], xv[0], v[1] * xv[1]) + fmaf(v[2], xv[2], v[3] * xv[3]);
                    const float b = fmaf(v[4], xv[4], v[5] * xv[5]) + fmaf(v[6], xv[6], v[7] * xv[7]);
                    float t = a + b;
                    t = xor_add(t, 8);
                    t = xor_add(t, 4);
                    t = xor_add(t, 2);
                    t = xor_add(t, 1);
                    s[e] = xor_add(t, 16);                     // the same bits in every lane
                }
                if (lane == c)
                    *reinterpret_cast<float4*>(S + ((int64_t)(r0 + i) * KC + c0 + c) * NE + e0) = make_float4(s[0], s[1], s[2], s[3]);
            }
        }
        done(r0);
    }
}

// One row's routing by one warp: 12 experts a lane, the logits summed over KS chunks in order (KS 0: S is the logits)
template <int KS = KC>
__device__ __forceinline__ void route_row(const float* S, const float* bias, int32_t* pick, float* wts, float scale,
                                          int shared_id, int topk, int slots) {
    const int lane = threadIdx.x & 31;
    constexpr int J = NE / 128;
    float sc[4 * J];
    int32_t key[4 * J];
    float lg[J][4] = {};
    float4 v[KS ? KS : 1][J];                                  // every load issued before the first sum
#pragma unroll
    for (int c = 0; c < (KS ? KS : 1); ++c)
#pragma unroll
        for (int j = 0; j < J; ++j) v[c][j] = ld_cg(reinterpret_cast<const float4*>(S + c * NE + 4 * (lane + 32 * j)));
#pragma unroll
    for (int c = 0; c < (KS ? KS : 1); ++c)
#pragma unroll
        for (int j = 0; j < J; ++j) {
            lg[j][0] += v[c][j].x;
            lg[j][1] += v[c][j].y;
            lg[j][2] += v[c][j].z;
            lg[j][3] += v[c][j].w;
        }
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float s = sqrt_softplus(lg[j][i]);
            sc[4 * j + i] = s;
            const float v = s + bias[4 * (lane + 32 * j) + i];
            const int32_t b = __float_as_int(v + 0.0f);       // ordered as signed integers; retired and NaN: INT_MIN
            key[4 * j + i] = v == v ? (b < 0 ? b ^ 0x7fffffff : b) : INT32_MIN;
        }
    float tot = 0.f, my_w = 1.f;
    int my_pick = shared_id;
    for (int k = 0; k < topk; ++k) {
        int bk = key[0], bi = 0;
        float bs = sc[0];
#pragma unroll
        for (int j = 1; j < 4 * J; ++j)
            if (key[j] > bk) {                                 // j ascends with the id within a lane
                bk = key[j];
                bi = j;
                bs = sc[j];
            }
        const int id = 4 * (lane + 32 * (bi >> 2)) + (bi & 3);
        const int m = __reduce_max_sync(0xffffffffu, bk);
        const int win = __reduce_min_sync(0xffffffffu, bk == m ? id : INT32_MAX);   // ties: the lowest id
        const float v = __shfl_sync(0xffffffffu, bs, (win >> 2) & 31);
        tot += v;
        if (lane == k) {
            my_pick = win;
            my_w = v;
        }
#pragma unroll
        for (int j = 0; j < 4 * J; ++j)
            if (4 * (lane + 32 * (j >> 2)) + (j & 3) == win) key[j] = INT32_MIN;
    }
    if (lane < slots) {
        pick[lane] = my_pick;
        wts[lane] = lane < topk ? __fdiv_rn(my_w, tot + 1e-20f) * scale : 1.0f;
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(TF_DS_CARD_GATE_PARTS_BLOCK) tf_ds_card_gate_parts(tf_ds_card_gate_parts_args a) {
    gate_tile(at<const uint16_t>(a.x), a.xs, at<const uint16_t>(a.w), at<float>(a.s), a.rows, [](int) {});
}

extern "C" __global__ void __launch_bounds__(TF_DS_CARD_GATE_ROUTE_BLOCK) tf_ds_card_gate_route(tf_ds_card_gate_route_args a) {
    __shared__ int flag;
    float* S = at<float>(a.scratch + 64);
    // the block that completes four rows' sums routes them, a warp a row, while the others go on with the next four
    gate_tile(at<const uint16_t>(a.x), a.xs, at<const uint16_t>(a.w), S, a.rows, [&](int r0) {
        if (!last_block(at<uint32_t>(a.scratch) + r0 / 4, gridDim.x * gridDim.y, flag)) return;
        const int64_t r = r0 + (threadIdx.x >> 5);
        if (r < a.rows)
            route_row(S + r * KC * NE, at<const float>(a.bias), at<int32_t>(a.pick) + r * a.slots, at<float>(a.wts) + r * a.slots,
                      a.scale, a.shared_id, a.topk, a.slots);
    });
}

// From ExLlamaV3's routing_gemv_rows_kernel, Copyright (c) 2025 Turboderp, MIT License; eight products add pairwise
template <int RB>
__device__ __forceinline__ void gemv_rows(const tf_ds_card_gate_logits_args& a) {
    __shared__ float sh[4][RB];
    const int e = blockIdx.x, r0 = blockIdx.y * RB, R = min(RB, a.rows - r0), tid = threadIdx.x, warp = tid >> 5;
    const uint4 *__restrict__ w8 = at<const uint4>(a.w) + (int64_t)e * (D / 8), *__restrict__ x8 = at<const uint4>(a.x) + r0 * (a.xs >> 3);
    const size_t xs8 = (size_t)(a.xs >> 3);
    float sum[RB] = {};
    for (int j = tid; j < D / 8; j += 128) {
        // every row's load issued before the first use: a branch a row would wait for them one by one
        const uint4 wq = w8[j];
        uint4 xq[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) xq[r] = x8[(r < R ? r : 0) * xs8 + j];
        const uint32_t wu[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const uint32_t xu[4] = {xq[r].x, xq[r].y, xq[r].z, xq[r].w};
            float t[4];                                        // eight products pairwise, then onto the thread's sum
#pragma unroll
            for (int q = 0; q < 4; ++q)
                t[q] = fmaf(bf(xu[q] & 0xffffu), hf(wu[q] & 0xffffu), bf(xu[q] >> 16) * hf(wu[q] >> 16));
            sum[r] += (t[0] + t[1]) + (t[2] + t[3]);
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
        if (RB > 1 && r >= R) continue;
        float s = sum[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if ((tid & 31) == 0) sh[warp][r] = s;
    }
    __syncthreads();
    if (tid < R) at<float>(a.lg)[(int64_t)(r0 + tid) * NE + e] = ((sh[0][tid] + sh[1][tid]) + sh[2][tid]) + sh[3][tid];
}

extern "C" __global__ void __launch_bounds__(TF_DS_CARD_GATE_LOGITS_BLOCK) tf_ds_card_gate_logits(tf_ds_card_gate_logits_args a) {
    if (a.rows == 1) gemv_rows<1>(a);
    else gemv_rows<4>(a);
}

// aux.hip's tf_ds_aux_route_parts: a row a block, a thread up to two experts
extern "C" __global__ void __launch_bounds__(TF_DS_CARD_ROUTE_PARTS_BLOCK) tf_ds_card_route_parts(tf_ds_card_route_parts_args a) {
    __shared__ float wv[2][8], wsc[2][8];
    __shared__ int32_t wi[2][8];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, ne = a.ne;
    const float *S = at<const float>(a.s) + (int64_t)r * max(a.kc, 1) * ne, *bias = at<const float>(a.bias);
    if (ne == NE && (a.kc == KC || a.kc == 0) && a.topk <= 32 && a.slots <= 32) {   // the shipped shape: one warp, no barriers
        if (warp) return;
        int32_t* pick = at<int32_t>(a.pick) + (int64_t)r * a.slots;
        float* wts = at<float>(a.wts) + (int64_t)r * a.slots;
        if (a.kc) route_row(S, bias, pick, wts, a.scale, a.shared_id, a.topk, a.slots);
        else route_row<0>(S, bias, pick, wts, a.scale, a.shared_id, a.topk, a.slots);
        return;
    }
    float sc[2], sel[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int e = tid + 256 * i;
        sc[i] = 0.f;
        sel[i] = NINF;
        if (e >= ne) continue;
        float lg = a.kc > 0 ? 0.f : S[e];
        for (int t = 0; t < a.kc; t += 10) {                   // ten chunks' loads wait together
            float v[10];
#pragma unroll
            for (int c = 0; c < 10; ++c) v[c] = t + c < a.kc ? S[(int64_t)(t + c) * ne + e] : 0.f;
#pragma unroll
            for (int c = 0; c < 10; ++c)
                if (t + c < a.kc) lg += v[c];
        }
        sc[i] = sqrt_softplus(lg);
        sel[i] = sc[i] + bias[e];
    }
    float tot = 0.f, my_w = 0.f;
    int my_pick = a.shared_id;
    for (int k = 0; k < a.topk; ++k) {
        const bool hi = sel[1] > sel[0];
        float v = hi ? sel[1] : sel[0], sv = hi ? sc[1] : sc[0];
        int idx = hi ? tid + 256 : tid;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, v, o), os = __shfl_down_sync(0xffffffffu, sv, o);
            const int oi = __shfl_down_sync(0xffffffffu, idx, o);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                sv = os;
                idx = oi;
            }
        }
        const int b = k & 1;
        if (lane == 0) {
            wv[b][warp] = v;
            wsc[b][warp] = sv;
            wi[b][warp] = idx;
        }
        __syncthreads();
        v = wv[b][0];
        sv = wsc[b][0];
        idx = wi[b][0];
#pragma unroll
        for (int w = 1; w < 8; ++w)
            if (wv[b][w] > v || (wv[b][w] == v && wi[b][w] < idx)) {
                v = wv[b][w];
                sv = wsc[b][w];
                idx = wi[b][w];
            }
        if (tid == k) {
            my_pick = idx;
            my_w = sv;
        }
        tot += sv;
        if (tid == idx) sel[0] = NINF;
        if (tid + 256 == idx) sel[1] = NINF;
    }
    if (tid < a.slots) {
        at<int32_t>(a.pick)[(int64_t)r * a.slots + tid] = my_pick;
        at<float>(a.wts)[(int64_t)r * a.slots + tid] = tid < a.topk ? __fdiv_rn(my_w, tot + 1e-20f) * a.scale : 1.0f;
    }
}
