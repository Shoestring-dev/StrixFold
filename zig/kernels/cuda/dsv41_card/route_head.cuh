// The head's selection: greedy token, candidates, the check for a logit that is not finite. Included by route.cu
#pragma once
namespace {

// aux.hip tf_ds_head_key_hi: x's bits (-0 as +0) in unsigned order; a non-NaN's is never 0
__device__ __forceinline__ uint32_t key_hi(float x) {
    const int32_t b = __float_as_int(x + 0.0f);
    return (uint32_t)(b < 0 ? b ^ 0x7fffffff : b) ^ 0x80000000u;
}

constexpr int TILE = TF_DS_CARD_HEAD_TILE, WANT = TF_DS_CARD_HEAD_WANT;

// Which of a block's keys (0 = none) are its `want` largest: k & mask >= prefix; a radix select by 8-bit digits
struct Select {
    uint32_t hist[256];
    uint64_t prefix, mask;
    int want, done;
};
template <int NV>
__device__ __forceinline__ void select_top(const uint64_t (&k)[NV], int want, Select& sh, uint64_t& prefix, uint64_t& mask) {
    const int tid = threadIdx.x, lane = tid & 31;
    prefix = 0;
    mask = 0;
    if (tid == 0) sh.want = want;
    for (int d = 56; d >= 0; d -= 8) {
        if (tid < 256) sh.hist[tid] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NV; ++j)
            if (k[j] && (k[j] & mask) == prefix) atomicAdd(&sh.hist[(k[j] >> d) & 255], 1u);
        __syncthreads();
        if (tid < 32) {
            uint32_t s = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += sh.hist[8 * lane + j];
            uint32_t suf = s;                                  // this lane's bins and every higher lane's
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t t = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += t;
            }
            const uint32_t w = sh.want;
            __syncwarp();                                      // every lane has read it before the winner writes the next
            uint32_t c = suf - s;
            if (c < w && suf >= w) {
                int b = 8 * lane + 7;
                while (c + sh.hist[b] < w) c += sh.hist[b--];
                sh.want = w - c;
                sh.prefix = prefix | ((uint64_t)b << d);
                sh.mask = mask | (255ull << d);
                sh.done = sh.hist[b] == w - c;
            }
        }
        __syncthreads();
        prefix = sh.prefix;
        mask = sh.mask;
        const bool done = sh.done;
        __syncthreads();
        if (done) break;
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(TF_DS_CARD_HEAD_ARGMAX_BLOCK) tf_ds_card_head_argmax(tf_ds_card_head_argmax_args a) {
    __shared__ uint32_t sh_hi[8], sh_id[8];
    __shared__ int flag;
    const int r = blockIdx.y, tid = threadIdx.x, lane = tid & 31, i0 = blockIdx.x * TILE;
    const float* row = at<const float>(a.logits) + (int64_t)r * a.ld;
    uint32_t hi = 0, id = 0xffffffffu;
#pragma unroll 4
    for (int o = tid; o < TILE; o += TF_DS_CARD_HEAD_ARGMAX_BLOCK) {
        const int i = i0 + o;
        if (i >= a.n) break;
        const float v = row[i];
        uint32_t k = v == v ? key_hi(v) : 0u;
        if (i == 0 && v != v) k = 0xffffffffu;                 // argmax_rows answers 0 when row[0] is NaN
        if (k > hi) {
            hi = k;
            id = i;
        }
    }
    uint32_t m = hi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
    uint32_t w = hi == m ? id : 0xffffffffu;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) w = min(w, __shfl_xor_sync(0xffffffffu, w, o));
    if (lane == 0) {
        sh_hi[tid >> 5] = m;
        sh_id[tid >> 5] = w;
    }
    __syncthreads();
    uint64_t* best = at<uint64_t>(a.scratch) + 2 * r;
    if (tid == 0) {
        uint64_t k = 0;
        for (int q = 0; q < 8; ++q) k = max(k, ((uint64_t)sh_hi[q] << 32) | (0xffffffffu - sh_id[q]));
        atomicMax(reinterpret_cast<unsigned long long*>(best), (unsigned long long)k);
    }
    if (last_block(reinterpret_cast<uint32_t*>(best + 1), gridDim.x, flag) && tid == 0)
        at<uint32_t>(a.out)[r] = 0xffffffffu - (uint32_t)atomicExch(reinterpret_cast<unsigned long long*>(best), 0ull);
}

extern "C" __global__ void __launch_bounds__(TF_DS_CARD_HEAD_FINITE_BLOCK) tf_ds_card_head_finite(tf_ds_card_head_finite_args a) {
    const int r = blockIdx.y, i0 = blockIdx.x * TILE;
    const uint32_t* row = at<const uint32_t>(a.logits) + (int64_t)r * a.ld;
#pragma unroll 4
    for (int o = threadIdx.x; o < TILE; o += TF_DS_CARD_HEAD_FINITE_BLOCK) {
        const int i = i0 + o;
        if (i >= a.n) break;
        if ((row[i] & 0x7f800000u) == 0x7f800000u) {
            atomicMax(at<uint32_t>(a.out), 0x80000000u - (((uint32_t)r << 17) + (uint32_t)i));
            break;
        }
    }
}

extern "C" __global__ void __launch_bounds__(TF_DS_CARD_HEAD_TOPK_BLOCK) tf_ds_card_head_topk(tf_ds_card_head_topk_args a) {
    __shared__ Select sel;
    __shared__ uint64_t top[WANT];
    __shared__ int flag, count, nan;
    const int r = blockIdx.y, tid = threadIdx.x, tiles = gridDim.x, i0 = blockIdx.x * TILE;
    const float* row = at<const float>(a.logits) + (int64_t)r * a.ld;
    uint8_t* out = at<uint8_t>(a.out) + (int64_t)r * a.stride;
    uint64_t* mine = at<uint64_t>(a.scratch) + (int64_t)r * (2 + tiles * WANT);
    uint64_t* lists = mine + 2;
    if (tid == 0) count = nan = 0;
    __syncthreads();
    // this tile's best `want` keys (value, then the lower id), the unused places 0
    uint64_t k[TILE / TF_DS_CARD_HEAD_TOPK_BLOCK];
    int n = 0, bad = 0;
#pragma unroll
    for (int j = 0; j < TILE / TF_DS_CARD_HEAD_TOPK_BLOCK; ++j) {
        const int i = i0 + tid + j * TF_DS_CARD_HEAD_TOPK_BLOCK;
        k[j] = 0;
        if (i >= a.n) continue;
        const float v = row[i];
        if (v == v) {
            k[j] = ((uint64_t)key_hi(v) << 32) | (0xffffffffu - (uint32_t)i);
            ++n;
        } else if (a.first && i < a.want) bad = 1;
    }
    if (n) atomicAdd(&count, n);
    if (bad) atomicOr(&nan, 1);
    if (tid < WANT) top[tid] = 0;
    __syncthreads();
    int want = min(a.want, count);
    __syncthreads();
    if (tid == 0) count = 0;
    if (blockIdx.x == 0 && tid == 0) *reinterpret_cast<uint64_t*>(out) = (uint64_t)nan;
    uint64_t prefix, mask;
    if (want > 0) {
        select_top(k, want, sel, prefix, mask);
#pragma unroll
        for (int j = 0; j < TILE / TF_DS_CARD_HEAD_TOPK_BLOCK; ++j)
            if (k[j] && (k[j] & mask) >= prefix) top[atomicAdd(&count, 1)] = k[j];
        __syncthreads();
    }
    if (tid < WANT) lists[blockIdx.x * WANT + tid] = top[tid];
    if (!last_block(reinterpret_cast<uint32_t*>(mine), tiles, flag)) return;
    // the row's best of the tiles' lists: at most 32 tiles
    uint64_t q[2];
    n = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = tid + j * TF_DS_CARD_HEAD_TOPK_BLOCK;
        q[j] = i < tiles * WANT ? ld_cg(lists + i) : 0ull;
        n += q[j] != 0;
    }
    if (tid == 0) count = 0;
    if (tid < WANT) top[tid] = 0;
    __syncthreads();
    if (n) atomicAdd(&count, n);
    __syncthreads();
    want = min(a.want, count);
    __syncthreads();
    if (tid == 0) count = 0;
    __syncthreads();
    if (want > 0) {
        select_top(q, want, sel, prefix, mask);
#pragma unroll
        for (int j = 0; j < 2; ++j)
            if (q[j] && (q[j] & mask) >= prefix) top[atomicAdd(&count, 1)] = q[j];
        __syncthreads();
    }
    // best first, so the bytes do not depend on which thread came first
    if (tid < a.want) {
        const uint64_t t = top[tid];
        int rank = tid;
        if (tid < want) {
            rank = 0;
            for (int j = 0; j < want; ++j) rank += top[j] > t;
        }
        const uint32_t id = 0xffffffffu - (uint32_t)t;
        uint32_t* o = reinterpret_cast<uint32_t*>(out + 8) + 2 * rank;
        o[0] = tid < want ? __float_as_uint(row[id]) : 0xff800000u;
        o[1] = tid < want ? id : 0xffffffffu;
    }
}
