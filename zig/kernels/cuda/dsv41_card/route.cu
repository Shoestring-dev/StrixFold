// The router, the shared expert's activation, the head and the glue kernels; route.h and README.md have the arguments.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include "route.h"

namespace {

constexpr float HAD_SCALE = 0.08838834764831845f;   // 1 / sqrt(128)
constexpr float NINF = -__builtin_huge_valf();
constexpr int NE = TF_DS_CARD_ROUTE_NE, D = TF_DS_CARD_ROUTE_D, CHUNK = 256, KC = D / CHUNK;

template <class T> __device__ __forceinline__ T* at(uint64_t a) { return reinterpret_cast<T*>(a); }

__device__ __forceinline__ float bf(uint32_t b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ float hf(uint32_t h) { return __half2float(__ushort_as_half((unsigned short)h)); }

// values other blocks of this launch wrote: past this SM's L1
__device__ __forceinline__ float4 ld_cg(const float4* p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint64_t ld_cg(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}

// true in the one block that completes `total` blocks (all its threads agree); the counter is zero again then
__device__ __forceinline__ bool last_block(uint32_t* cnt, uint32_t total, int& flag_sh) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        flag_sh = atomicAdd(cnt, 1u) == total - 1;
        if (flag_sh) *cnt = 0;
    }
    __syncthreads();
    const bool last = flag_sh != 0;
    __threadfence();
    return last;
}

}  // namespace

#include "route_gate.cuh"

// ---- the shared expert's activation ----

// exl3.hip gateup_act from g and u after svh: a warp 128 columns of a row
extern "C" __global__ void __launch_bounds__(TF_DS_CARD_SWIGLU_BLOCK) tf_ds_card_swiglu_rot(tf_ds_card_swiglu_args a) {
    const int lane = threadIdx.x & 31, nblk = a.width / 128, item = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int r = item / nblk, n = (item % nblk) * 128 + 4 * lane;
    if (r >= a.rows) return;
    const float4 g4 = *at<const float4>(a.g + ((int64_t)r * a.ld + n) * 4), u4 = *at<const float4>(a.u + ((int64_t)r * a.ld + n) * 4);
    const uint2 s2 = *at<const uint2>(a.suh + n * 2);
    const float gv[4] = {g4.x, g4.y, g4.z, g4.w}, uv[4] = {u4.x, u4.y, u4.z, u4.w};
    const float s[4] = {hf(s2.x & 0xffffu), hf(s2.x >> 16), hf(s2.y & 0xffffu), hf(s2.y >> 16)};
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float gg = gv[j], uu = uv[j];
        if (a.limit > 0.f) {
            gg = fminf(gg, a.limit);
            uu = fminf(fmaxf(uu, -a.limit), a.limit);
        }
        v[j] = __fdiv_rn(gg, 1.f + expf(-gg)) * uu * s[j];
    }
    const float p = v[0] + v[1], q = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = p + c;
    v[1] = q + d;
    v[2] = p - c;
    v[3] = q - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
    uint32_t h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = __half_as_ushort(__float2half_rn(v[j] * HAD_SCALE));
    *at<uint2>(a.h + ((int64_t)r * a.ldh + n) * 2) = make_uint2(h[0] | (h[1] << 16), h[2] | (h[3] << 16));
}

// dense.hip tf_ds_dense_swiglu: a NaN stays one through the clamps
extern "C" __global__ void __launch_bounds__(TF_DS_CARD_SWIGLU_BLOCK) tf_ds_card_swiglu(tf_ds_card_swiglu_args a) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)a.rows * a.width) return;
    const int64_t r = i / a.width, j = i % a.width;
    float g = at<const float>(a.g)[r * a.ld + j], u = at<const float>(a.u)[r * a.ld + j];
    if (a.limit > 0.0f) {
        u = u < -a.limit ? -a.limit : (u > a.limit ? a.limit : u);
        g = g > a.limit ? a.limit : g;
    }
    at<__nv_bfloat16>(a.h)[r * a.ldh + j] = __float2bfloat16_rn(__fdiv_rn(g, 1.0f + expf(-g)) * u);
}

extern "C" __global__ void __launch_bounds__(TF_DS_CARD_MOE_ADD_BLOCK) tf_ds_card_moe_add(tf_ds_card_moe_add_args a) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n / 4) return;
    const auto pair = [i](uint64_t p, uint64_t q, float (&o)[4]) {
        const float4 x = p ? at<const float4>(p)[i] : at<const float4>(q)[i];
        o[0] = x.x; o[1] = x.y; o[2] = x.z; o[3] = x.w;
        if (p && q) {
            const float4 y = at<const float4>(q)[i];
            o[0] += y.x; o[1] += y.y; o[2] += y.z; o[3] += y.w;
        }
    };
    float v[4], t[4];
    const bool first = a.r0 || a.s0;
    if (first) pair(a.r0, a.s0, v);
    if (a.r1 || a.s1) {
        pair(a.r1, a.s1, t);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = first ? v[j] + t[j] : t[j];
    } else if (!first) return;
    if (a.flags & TF_DS_CARD_MOE_ADD_F32) {
        at<float4>(a.out)[i] = make_float4(v[0], v[1], v[2], v[3]);
        return;
    }
    uint32_t h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = __bfloat16_as_ushort(__float2bfloat16_rn(v[j]));
    at<uint2>(a.out)[i] = make_uint2(h[0] | (h[1] << 16), h[2] | (h[3] << 16));
}

#include "route_head.cuh"
#include "route_glue.cuh"
