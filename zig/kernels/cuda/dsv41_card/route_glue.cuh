// Casts, row copies and the argmax kernels with glue.hip's names and parameters. route.cu includes this once.
#pragma once
#define TF_DS_CARD_EACH(count) \
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < (count); i += uint64_t(gridDim.x) * blockDim.x)

extern "C" __global__ void __launch_bounds__(256) tf_ds_card_bf16_to_f32(const uint16_t* input, float* output, uint64_t count) {
    TF_DS_CARD_EACH(count) output[i] = bf(input[i]);
}
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_f16_to_f32(const __half* input, float* output, uint64_t count) {
    TF_DS_CARD_EACH(count) output[i] = __half2float(input[i]);
}
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_f32_to_bf16(const float* input, __nv_bfloat16* output, uint64_t count) {
    TF_DS_CARD_EACH(count) output[i] = __float2bfloat16_rn(input[i]);
}
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_add2_bf16(const float* g0, const float* g1, __nv_bfloat16* output, uint64_t count) {
    TF_DS_CARD_EACH(count) output[i] = __float2bfloat16_rn(__fadd_rn(g0[i], g1[i]));
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_card_scatter_rows(const uint8_t* src, int64_t src_ld, const int64_t* idx, uint8_t* dst,
                                                                          int64_t dst_ld, int64_t bytes, int32_t rows) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const uint8_t* s = src + (int64_t)r * src_ld;
    uint8_t* d = dst + idx[r] * dst_ld;
    if ((((uintptr_t)s | (uintptr_t)d | (uintptr_t)bytes) & 15) == 0) {
        for (int64_t j = threadIdx.x; j < bytes / 16; j += blockDim.x) ((uint4*)d)[j] = ((const uint4*)s)[j];
    } else {
        for (int64_t j = threadIdx.x; j < bytes; j += blockDim.x) d[j] = s[j];
    }
}

// (glue.hip copies bytes; 16-byte words where a row allows it: the same bytes)
extern "C" __global__ void __launch_bounds__(256) tf_ds_card_gather_rows(const uint8_t* source, uint8_t* destination, const int64_t* indices,
                                                                         uint64_t rows, uint64_t source_rows, uint64_t row_bytes,
                                                                         uint32_t* invalid) {
    const uint64_t row = blockIdx.x;
    if (row >= rows) return;
    const int64_t pick = indices[row];
    if (pick < 0 || uint64_t(pick) >= source_rows) {
        if (threadIdx.x == 0) atomicExch(invalid, 1u);
        return;
    }
    const uint8_t* s = source + uint64_t(pick) * row_bytes;
    uint8_t* d = destination + row * row_bytes;
    if ((((uintptr_t)s | (uintptr_t)d | (uintptr_t)row_bytes) & 15) == 0) {
        for (uint64_t j = threadIdx.x; j < row_bytes / 16; j += blockDim.x) ((uint4*)d)[j] = ((const uint4*)s)[j];
    } else {
        for (uint64_t j = threadIdx.x; j < row_bytes; j += blockDim.x) d[j] = s[j];
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_card_strided_copy(const uint8_t* source, uint8_t* destination, uint64_t outer,
                                                                          uint64_t middle, uint64_t inner_bytes, uint64_t source_outer,
                                                                          uint64_t source_middle, uint64_t destination_outer,
                                                                          uint64_t destination_middle) {
    const uint64_t group = blockIdx.x, total = middle * inner_bytes;
    for (uint64_t i = threadIdx.x; group < outer && i < total; i += blockDim.x) {
        const uint64_t row = i / inner_bytes, byte = i % inner_bytes;
        destination[group * destination_outer + row * destination_middle + byte] = source[group * source_outer + row * source_middle + byte];
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_card_copy_rows16(const uint4* src, uint64_t src_ld, uint4* dst, uint64_t dst_ld, uint64_t n16) {
    const uint64_t r = blockIdx.y, i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n16) dst[r * dst_ld + i] = src[r * src_ld + i];
}

namespace {

// glue.hip's scan: a row's first largest value and its index over a block of 1024, in lane 0 of warp 0 (true there)
__device__ __forceinline__ void best_of(float& bv, int& bi) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
}
__device__ __forceinline__ bool row_argmax(const float* row, int n, float& bv, int& bi) {
    __shared__ float sv[32];
    __shared__ int si[32];
    bv = NINF;
    bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = row[i];
        if (v == v && (v > bv || (v == bv && i < bi))) {
            bv = v;
            bi = i;
        }
    }
    best_of(bv, bi);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp != 0) return false;
    bv = lane < nw ? sv[lane] : NINF;
    bi = lane < nw ? si[lane] : 0x7fffffff;
    best_of(bv, bi);
    return lane == 0;
}
struct HeadPair {
    float v;
    uint32_t id;
};

}  // namespace

extern "C" __global__ void __launch_bounds__(1024) tf_ds_card_argmax_rows(const float* logits, uint64_t ld, int32_t n, uint32_t* out) {
    const float* row = logits + (uint64_t)blockIdx.x * ld;
    float v;
    int i;
    if (row_argmax(row, n, v, i)) out[blockIdx.x] = row[0] != row[0] ? 0u : (uint32_t)i;
}

extern "C" __global__ void __launch_bounds__(1024) tf_ds_card_argmax_half(const float* logits, uint64_t ld, int32_t n, int32_t first, HeadPair* out) {
    const float* row = logits + (uint64_t)blockIdx.x * ld;
    float v;
    int i;
    if (!row_argmax(row, n, v, i)) return;
    const bool bad = first && row[0] != row[0];
    out[blockIdx.x].v = bad ? row[0] : v;
    out[blockIdx.x].id = bad ? 0u : (uint32_t)i;
}

extern "C" __global__ void __launch_bounds__(32) tf_ds_card_head_merge(const HeadPair* pairs, uint32_t rows, uint32_t world, uint32_t half, uint32_t* out) {
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float bv = pairs[r].v;
    uint32_t bi = pairs[r].id;
    if (bv != bv) {
        out[r] = 0u;
        return;
    }
    for (uint32_t k = 1; k < world; k++) {
        const HeadPair p = pairs[(uint64_t)k * rows + r];
        const uint32_t id = k * half + p.id;
        if (p.v > bv || (p.v == bv && id < bi)) {
            bv = p.v;
            bi = id;
        }
    }
    out[r] = bi;
}

// 32 threads: Ops.gpuClock's launch
extern "C" __global__ void __launch_bounds__(32) tf_ds_card_clock(uint64_t* buf, uint32_t tag, uint32_t reset, uint32_t cap) {
    if (threadIdx.x == 0) {
        uint64_t t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        const uint64_t i = reset ? 0 : buf[0];
        if (i < cap) {
            buf[1 + 2 * i] = t;
            buf[2 + 2 * i] = tag;
            buf[0] = i + 1;
        }
    }
}
