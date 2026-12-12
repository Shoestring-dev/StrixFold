/* The drafter's Markov step for a sampled stream on gfx1151, in place of the Triton _score and _finish (kernels.py at
 * 222a9c0b: markov.py's _score, _finish). ADAPTER.md section 6: group "aux", one by-value struct
 * (tf_ds_aux_markov_race_args, abi.h), registered in registry.json.
 *
 * Why: a sampled request's verify row draws its token as the best of logit / temperature + g(seed, position, token)
 * over the target's top_k (sampling.zig: g = -log(-log(u)), u a splitmix64 hash of the key), while the Triton step
 * drafts the drafter's single best token whatever the request's sampling is. A greedy draft lands with the target's
 * probability of that one token. Here the drafter draws with the same g the verify row will use, on its own scores
 * over a draft temperature, so where the drafter's distribution is near the target's both pick the same token.
 * The drafts stay proposals: the verify rows draw as before, so the reply's tokens do not depend on this kernel.
 *
 * What it computes, for each row r (a stream's step) of this rank's n_cols vocabulary columns: score[c] =
 * lg[r, c] + fp32(bias[c]) (one fp32 add, as _score; the bias the previous token's cached row, else its staging
 * row), v[c] = score[c] * inv_t + g(seed, position + step, id0 + c) when the row's key has inv_t > 0, else score[c]
 * (a greedy stream in a pass with sampled ones: _score's pick); the best v in _score's order (a NaN above
 * everything, then the larger, ties to the lower token id: so a greedy row's pick is _score's and _finish's bit for
 * bit) as (value, token id, 0, 0) fp32 into send[r], what _finish hands the ranks' gather and _pick reads.
 * g is fp32: the host's u (the double nearest ((bits >> 11) + 0.5) 2^-53), -log(u) from u below a half and from
 * 1 - u above it, within a few fp32 ulps of the host's double (a difference decides only near ties).
 * Work: a row a block (1024 threads, 32 waves), a thread every 1024th column. */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include "abi.h"

#define TF_GLOBAL __attribute__((address_space(1)))

namespace {
template <class T> __device__ inline TF_GLOBAL T* gp(uint64_t a) { return (TF_GLOBAL T*)a; }

// sampling.zig's mix (splitmix64's finalizer)
__device__ inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// -log(-log(u)) of the key bits' uniform (sampling.zig's uniform: the double nearest ((bits >> 11) + 0.5) 2^-53).
// Below a half that double is exact; from a half on it is (a + (a & 1)) 2^-53 (a tie, to even), and -log(u) comes
// from 1 - u. (tri_markov.raceGumbel is this function on the host.)
__device__ inline float gumbel(uint64_t bits) {
    const uint64_t a = bits >> 11;
    float e;                                                   // -log(u)
    if (a < (1ull << 52)) e = -logf(((float)a + 0.5f) * 0x1p-53f);
    else e = -log1pf(-((float)((1ull << 53) - a - (a & 1ull)) * 0x1p-53f));
    return -logf(e);
}

// _score's order (kernels.py _better, torch.argmax's): a NaN above everything, then the larger value, ties (and a NaN
// against a NaN) to the lower token
__device__ inline bool better(float v, int i, float bv, int bi) {
    const bool n1 = v != v, n2 = bv != bv;
    return (n1 && (!n2 || i < bi)) || (!n1 && !n2 && (v > bv || (v == bv && i < bi)));
}
}  // namespace

extern "C" __global__ __launch_bounds__(1024) void tf_ds_aux_markov_race(tf_ds_aux_markov_race_args a) {
    const int r = blockIdx.x;
    if (r >= a.n_rows) return;
    const float ninf = -__int_as_float(0x7f800000);
    const int64_t tok = gp<const int64_t>(a.tok)[(int64_t)r * a.t_stride];
    const int32_t slot = gp<const int32_t>(a.slot)[tok];
    const TF_GLOBAL uint16_t* bias =
        slot >= 0 ? gp<const uint16_t>(a.cache) + (int64_t)slot * a.c_row : gp<const uint16_t>(a.stage) + (int64_t)r * a.s_row;
    const TF_GLOBAL float* lg = gp<const float>(a.lg) + (int64_t)r * a.l_row;
    const TF_GLOBAL tf_ds_markov_key* kp = gp<const tf_ds_markov_key>(a.keys) + r;
    const float inv_t = kp->inv_t;
    const bool sampled = inv_t > 0.0f;
    const uint64_t h = mix64(mix64(kp->seed + 0x9E3779B97F4A7C15ull) ^ ((kp->position + (uint64_t)a.step) * 0xD1B54A32D192ED03ull));
    float bv = ninf;
    int bi = 0x7fffffff;
    for (int c = threadIdx.x; c < a.n_cols; c += blockDim.x) {
        const float score = lg[c] + __half2float(__ushort_as_half(bias[c]));
        const int id = a.id0 + c;
        const float v = sampled ? score * inv_t + gumbel(mix64(h ^ (uint64_t)id)) : score;
        if (better(v, id, bv, bi)) {
            bv = v;
            bi = id;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off, 32);
        const int oi = __shfl_down(bi, off, 32);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp != 0) return;
    const int nw = (blockDim.x + 31) >> 5;
    bv = lane < nw ? sv[lane] : ninf;
    bi = lane < nw ? si[lane] : 0x7fffffff;
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off, 32);
        const int oi = __shfl_down(bi, off, 32);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        TF_GLOBAL float* send = gp<float>(a.send) + 4 * (int64_t)r;
        send[0] = bv;
        send[1] = (float)(bi == 0x7fffffff ? a.id0 : bi);     // (no columns: this rank's first token, at -inf)
        send[2] = 0.0f;
        send[3] = 0.0f;
    }
}

// Multi-CTA Markov race pass 1 (64 WGs/row at 64,640 cols): 1024 columns per WG (256 threads x 4 cols),
// vectorized float4/uint2 loads; keys == nullptr runs pure greedy (_score bit-exact).
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_markov_race_part(
    const float* lg, const int64_t* tok, const int32_t* slot, const uint16_t* cache, const uint16_t* stage,
    const tf_ds_markov_key* keys, float* pv, int32_t* pi,
    int64_t l_row, int64_t t_stride, int64_t c_row, int64_t s_row,
    int32_t n_rows, int32_t n_cols, int32_t id0, int32_t step, int32_t n_part) {
    const int tile = blockIdx.x;
    const int r = blockIdx.y;
    if (r >= n_rows || tile >= n_part) return;
    const float ninf = -__int_as_float(0x7f800000);
    const int64_t t_id = tok[(int64_t)r * t_stride];
    const int32_t sl = slot[t_id];
    const uint16_t* bias = sl >= 0 ? cache + (int64_t)sl * c_row : stage + (int64_t)r * s_row;
    const float* lgr = lg + (int64_t)r * l_row;
    float inv_t = 0.0f;
    uint64_t h = 0;
    if (keys != nullptr) {
        const tf_ds_markov_key k = keys[r];
        inv_t = k.inv_t;
        if (inv_t > 0.0f) {
            h = mix64(mix64(k.seed + 0x9E3779B97F4A7C15ull) ^ ((k.position + (uint64_t)step) * 0xD1B54A32D192ED03ull));
        }
    }
    const bool sampled = inv_t > 0.0f;
    float bv = ninf;
    int bi = 0x7fffffff;
    const int c0 = tile * 1024 + (int)threadIdx.x * 4;
    if (c0 + 3 < n_cols && (((uintptr_t)(lgr + c0) & 15) == 0) && (((uintptr_t)(bias + c0) & 7) == 0)) {
        const float4 lv = *reinterpret_cast<const float4*>(lgr + c0);
        const uint2 bv2 = *reinterpret_cast<const uint2*>(bias + c0);
        const float ls[4] = {lv.x, lv.y, lv.z, lv.w};
        const uint16_t bs[4] = {
            (uint16_t)(bv2.x & 0xffffu), (uint16_t)(bv2.x >> 16),
            (uint16_t)(bv2.y & 0xffffu), (uint16_t)(bv2.y >> 16),
        };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int id = id0 + c0 + j;
            const float score = ls[j] + __half2float(__ushort_as_half(bs[j]));
            const float v = sampled ? score * inv_t + gumbel(mix64(h ^ (uint64_t)id)) : score;
            if (better(v, id, bv, bi)) {
                bv = v;
                bi = id;
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c0 + j;
            if (c >= n_cols) break;
            const int id = id0 + c;
            const float score = lgr[c] + __half2float(__ushort_as_half(bias[c]));
            const float v = sampled ? score * inv_t + gumbel(mix64(h ^ (uint64_t)id)) : score;
            if (better(v, id, bv, bi)) {
                bv = v;
                bi = id;
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off, 32);
        const int oi = __shfl_down(bi, off, 32);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        bv = lane < 8 ? sv[lane] : ninf;
        bi = lane < 8 ? si[lane] : 0x7fffffff;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down(bv, off, 32);
            const int oi = __shfl_down(bi, off, 32);
            if (better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            pv[(int64_t)r * n_part + tile] = bv;
            pi[(int64_t)r * n_part + tile] = bi;
        }
    }
}

// Multi-CTA Markov race pass 2: reduce n_part tile bests per row into send[r] = (bv, bi, 0, 0).
extern "C" __global__ __launch_bounds__(64) void tf_ds_aux_markov_race_finish(
    const float* pv, const int32_t* pi, float* send, int32_t n_rows, int32_t n_part, int32_t id0) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const float ninf = -__int_as_float(0x7f800000);
    const float* pvr = pv + (int64_t)r * n_part;
    const int32_t* pir = pi + (int64_t)r * n_part;
    float bv = ninf;
    int bi = 0x7fffffff;
    for (int t = threadIdx.x; t < n_part; t += 64) {
        const float v = pvr[t];
        const int i = pir[t];
        if (better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down(bv, off, 32);
        const int oi = __shfl_down(bi, off, 32);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[2];
    __shared__ int si[2];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        if (better(sv[1], si[1], bv, bi)) {
            bv = sv[1];
            bi = si[1];
        }
        float* out = send + 4 * (int64_t)r;
        out[0] = bv;
        out[1] = (float)(bi == 0x7fffffff ? id0 : bi);
        out[2] = 0.0f;
        out[3] = 0.0f;
    }
}

// Fused drafter confidence head: out[i * steps + j] = dot([bf16->f32(xc[i * block + j]), bf16->f32(emb[tok[i * ts + j]])], confw).
// Replaces 5 + 2*N launches (memset, gatherRows, toF32 x2, copyRows x2, hipBLAS sgemv) with 1 launch.
extern "C" __global__ __launch_bounds__(256) void tf_ds_aux_draft_conf(
    const uint16_t* xc, const uint16_t* emb, const int64_t* tok, const float* confw, float* out,
    int32_t d, int32_t rank, int32_t block, int32_t steps, int32_t ts, int32_t n_streams, int32_t vocab) {
    const int row = blockIdx.x;
    const int total = n_streams * steps;
    if (row >= total) return;
    const int i = row / steps;
    const int j = row % steps;
    const uint16_t* xcr = xc + ((int64_t)i * block + j) * d;
    const int64_t t_id = tok[(int64_t)i * ts + j];
    const uint16_t* emr = (t_id >= 0 && t_id < vocab) ? emb + t_id * rank : nullptr;
    float sum = 0.0f;
    if ((d & 3) == 0 && (((uintptr_t)xcr & 7) == 0) && (((uintptr_t)confw & 15) == 0)) {
        const uint2* x4 = reinterpret_cast<const uint2*>(xcr);
        const float4* w4 = reinterpret_cast<const float4*>(confw);
        const int d4 = d >> 2;
        for (int k = threadIdx.x; k < d4; k += 256) {
            const uint2 x = x4[k];
            const float4 w = w4[k];
            sum += __uint_as_float((x.x & 0xffffu) << 16) * w.x;
            sum += __uint_as_float(x.x & 0xffff0000u) * w.y;
            sum += __uint_as_float((x.y & 0xffffu) << 16) * w.z;
            sum += __uint_as_float(x.y & 0xffff0000u) * w.w;
        }
    } else {
        for (int k = threadIdx.x; k < d; k += 256) {
            sum += __uint_as_float((uint32_t)xcr[k] << 16) * confw[k];
        }
    }
    if (emr != nullptr) {
        const float* wr = confw + d;
        for (int k = threadIdx.x; k < rank; k += 256) {
            sum += __uint_as_float((uint32_t)emr[k] << 16) * wr[k];
        }
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down(sum, off, 32);
    __shared__ float sw[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) sw[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < 8 ? sw[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) sum += __shfl_down(sum, off, 32);
        if (lane == 0) out[row] = sum;
    }
}
