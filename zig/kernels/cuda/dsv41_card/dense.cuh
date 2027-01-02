// dense.cu's device code; the main loop has the shape of ExLlamaV3's exl3_gemv_fp32.cu (MIT, (c) 2025 Turboderp).
#ifndef TF_DS_CARD_DENSE_CUH
#define TF_DS_CARD_DENSE_CUH

#include <cuda_runtime.h>
#include <stdint.h>

#include "dense.h"

// Tests only: 1 codebook, 2 a sum by rows, 3 no wait in a pair, 4 row 8 of 9, 5 the K2 = 12 pair, 6 RoPE once a block
#ifndef TF_DS_CARD_DENSE_BREAK
#define TF_DS_CARD_DENSE_BREAK 0
#endif

namespace tf_ds_card_dense {

#define TF_FI __device__ __forceinline__

template <bool B>
struct Bool { static constexpr bool value = B; };

constexpr float HAD_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
constexpr int F16 = TF_DS_CARD_F16, BF16 = TF_DS_CARD_BF16, F32 = TF_DS_CARD_F32;

// ---- conversions, loads, stores ----

TF_FI float h2f(uint32_t bits) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"((unsigned short)bits));
    return r;
}
TF_FI uint32_t f2h(float f) {
    unsigned short r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
}
TF_FI uint32_t f2b(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
TF_FI float bf16r(float f) { return __uint_as_float(f2b(f) << 16); }

TF_FI void load4(uint64_t p, int dt, size_t i, float (&v)[4]) {
    if (dt == F32) {
        const float4 q = *(const float4*)((const float*)p + i);
        v[0] = q.x; v[1] = q.y; v[2] = q.z; v[3] = q.w;
        return;
    }
    const uint2 q = *(const uint2*)((const uint16_t*)p + i);
    const uint32_t h[4] = {q.x & 0xffffu, q.x >> 16, q.y & 0xffffu, q.y >> 16};
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = dt == F16 ? h2f(h[j]) : __uint_as_float(h[j] << 16);
}
TF_FI void store4(uint64_t p, int dt, size_t i, const float (&v)[4]) {
    if (dt == F32) {
        *(float4*)((float*)p + i) = make_float4(v[0], v[1], v[2], v[3]);
        return;
    }
    uint32_t h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = dt == F16 ? f2h(v[j]) : f2b(v[j]);
    *(uint2*)((uint16_t*)p + i) = make_uint2(h[0] | h[1] << 16, h[2] | h[3] << 16);
}

// ---- the rotations and the epilogue (linear_common.cuh's order; compiled without contraction, fused ops as fmaf) ----

TF_FI void butterflies(float (&v)[4], int lane) {
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
}
TF_FI void rot128_in(float (&v)[4], const float (&s)[4], int lane) {
    const float p1 = v[1] * s[1], p3 = v[3] * s[3];
    const float a = fmaf(v[0], s[0], p1), b = fmaf(v[0], s[0], -p1);
    const float c = fmaf(v[2], s[2], p3), d = fmaf(v[2], s[2], -p3);
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
    butterflies(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
}
// One row's 128 column sums (4 a lane) to the layer's outputs: H, svh, bias, RoPE, y, the next layer's rotated input.
TF_FI void finish(const tf_ds_exl3_glayer& L, float (&v)[4], int lane, size_t row, int col0) {
    const int col = col0 + 4 * lane;
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
    butterflies(v, lane);
    float s[4];
    load4(L.svh, F16, col, s);
    if (L.bias) {
        float t[4];
        load4(L.bias, F16, col, t);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = fmaf(v[j] * HAD_SCALE, s[j], t[j]);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * s[j];
    }
    if (L.rcos) {
        const int d0 = TF_DS_CARD_DENSE_BREAK == 6 ? col0 % L.rhd + 4 * lane : col % L.rhd, lo = L.rhd - L.rrd, hr = L.rrd >> 1;
        if (d0 >= lo) {
            const int64_t p = ((const int64_t*)L.rpos)[row];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int j = (d0 + 2 * q - lo) >> 1;
                const float cs = ((const float*)L.rcos)[p * hr + j], sn = ((const float*)L.rsin)[p * hr + j];
                const float xe = bf16r(v[2 * q]), xo = bf16r(v[2 * q + 1]);
                v[2 * q] = fmaf(xe, cs, -(xo * sn));
                v[2 * q + 1] = fmaf(xe, sn, xo * cs);
            }
        }
    }
    store4(L.y, L.y_dtype, row * (size_t)L.ldy + col, v);
    if (L.rsuh) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            v[j] = L.y_dtype == BF16 ? bf16r(v[j]) : L.y_dtype == F16 ? h2f(f2h(v[j])) : v[j];
        load4(L.rsuh, F16, L.roff + col, s);
        rot128_in(v, s, lane);
        store4(L.rxh, F16, row * (size_t)L.ldr + L.roff + col, v);
    }
}

// ---- the trellis: value p of a tile is the 16-bit window ending at stream bit E(p) (MSB first, mod 128 K2) ----

template <int K2>
__host__ __device__ constexpr int stream_end(int p) {
    return (K2 & 1) ? ((p + 1) * K2 - ((p + 1) & 1)) / 2 : (p + 1) * (K2 / 2);
}
// The three words holding lane l's windows 8 l .. 8 l + 7, and the first window's bit offset in the first.
struct LaneWords { int w0, w1, w2, off; };
template <int K2>
TF_FI LaneWords lane_words(int lane) {
    constexpr int TW = 4 * K2;
    const int first = 4 * lane * K2 + K2 / 2 - 16 + 128 * K2;
    LaneWords l;
    l.w0 = (first >> 5) % TW;
    l.w1 = (l.w0 + 1) % TW;
    l.w2 = (l.w0 + 2) % TW;
    l.off = first & 31;
    return l;
}
template <int K2>
TF_FI void lane_states(uint32_t a, uint32_t b, uint32_t c, const LaneWords& l, uint32_t (&s)[8]) {
    const uint32_t hi = __funnelshift_l(b, a, l.off), mid = __funnelshift_l(c, b, l.off), lo = c << l.off;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = stream_end<K2>(j) - stream_end<K2>(0);
        s[j] = d <= 16   ? (hi >> (16 - d)) & 0xffffu
               : d < 32  ? __funnelshift_l(mid, hi, d) >> 16
               : d <= 48 ? (mid >> (48 - d)) & 0xffffu
                         : __funnelshift_l(lo, mid, d - 32) >> 16;
    }
}
TF_FI uint32_t lds(uint32_t at) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(at) : "memory");
    return v;
}
// Two mul1 values as fp16 x 2: fp16(1024 + the byte sum of s * 0x83DCD12D) * 0x1EEE + 0xC931, one rounding.
TF_FI uint32_t decode2(uint32_t s0, uint32_t s1) {
    const uint32_t a = __dp4a(s0 * 0x83DCD12Du, 0x01010101u, 0x64006400u);
    const uint32_t b = __dp4a(s1 * 0x83DCD12Du, 0x01010101u, 0u);
    uint32_t t = a + (b << 16), r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;"
        : "=r"(r)
        : "r"(t), "r"(TF_DS_CARD_DENSE_BREAK == 1 ? 0x1eef1eeeu : 0x1eee1eeeu), "r"(0xc931c931u));
    return r;
}
TF_FI void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Block b of layer L: 128 columns of K split b / (N / 128); red: M x 128 floats. PAIR: README.md, the hand-over
template <int K2, bool PAIR, typename Args>
TF_FI void glinear_block(const Args& args, int* ctl) {
    constexpr int TW = 4 * K2, PW = 2 * TW, RING = 4; // a warp's words a k tile; k tiles in flight or in use
    __shared__ __align__(16) uint32_t ring[4][RING][PW];
    __shared__ int last;
    extern __shared__ __align__(16) float red[];

    int task = blockIdx.x;
    if constexpr (PAIR) {
        if (threadIdx.x == 0) last = atomicAdd(ctl, 1);
        __syncthreads();
        task = last;
        __syncthreads();
    }
    int li = 0;
#pragma unroll
    for (int q = 1; q < (int)(sizeof(args.l) / sizeof(args.l[0])); ++q)
        if (q < args.n && task >= args.l[q].first) li = q;
    const tf_ds_exl3_glayer& L = args.l[li];
    const int M = args.M, N = L.N, SK = L.SK, NB = N >> 7;
    const int b = task - L.first, nb = b % NB, split = b / NB, col0 = nb * 128;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int steps = (L.K >> 4) / SK, kt0 = split * steps;
    const int64_t stride_k = L.stride_k;
    const uint32_t* words = (const uint32_t*)L.T + nb * L.stride_nb + (int64_t)kt0 * stride_k + warp * PW + lane * 4;
    if (threadIdx.x < 2 && split == SK - 1) { // the epilogue's scales, read last, into L2 now
        asm volatile("prefetch.global.L2 [%0];" :: "l"((const uint16_t*)L.svh + col0 + threadIdx.x * 64));
        if (L.rsuh) asm volatile("prefetch.global.L2 [%0];" :: "l"((const uint16_t*)L.rsuh + L.roff + col0 + threadIdx.x * 64));
    }
    const LaneWords lw = lane_words<K2>(lane);
    // shared addresses as numbers: the warp's ring, a slot of it, this lane's 16 bytes and three words of the slot
    const uint32_t ring0 = (uint32_t)__cvta_generic_to_shared(ring[warp]), put0 = ring0 + lane * 16;
    const uint32_t get0 = ring0 + lw.w0 * 4, get1 = ring0 + lw.w1 * 4, get2 = ring0 + lw.w2 * 4;
    const int64_t step_bytes = stride_k * 4;
    const bool loads = lane < PW / 4;
    const auto slot = [](int j) { return (uint32_t)(j & (RING - 1)) * (PW * 4); };
    const auto fetch = [&](int j) { // the next k tile's words, in order
        if (loads && j < steps)
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(put0 + slot(j)), "l"(words) : "memory");
        words = (const uint32_t*)((const char*)words + step_bytes);
        asm volatile("cp.async.commit_group;");
    };
#pragma unroll
    for (int j = 0; j < RING - 1; ++j) fetch(j);

    if constexpr (PAIR) {
        if (li == args.n - 1) { // the weights are on their way; now the rows
            if (threadIdx.x == 0) {
                const int need = (L.K / SK) >> 7;
                while (TF_DS_CARD_DENSE_BREAK != 3 && *(volatile int*)(ctl + 2 + split) < need) {}
                __threadfence();
                if (atomicAdd(ctl + 1, 1) == NB * SK - 1)
                    for (int q = 0; q < TF_DS_CARD_PAIR_CTL; ++q) ((volatile int*)ctl)[q] = 0;
            }
            __syncthreads();
        }
    }

    // this lane's A words: rows g and g + 8; up to 8 rows, rows 8-15 repeat 0-7 and are never stored
    const uint16_t* xh = (const uint16_t*)L.xh + kt0 * 16;
    const uint32_t* x0 = (const uint32_t*)(xh + (size_t)min(g, M - 1) * L.ldx) + t4;
    const uint32_t* x1 = (const uint32_t*)(xh + (size_t)min(g + 8, M - 1) * L.ldx) + t4;
    float acc[2][2][4] = {};
    const auto walk = [&](auto wide) {
        for (int j = 0; j < steps; ++j) {
            uint32_t a[4];
            a[0] = *x0; a[2] = x0[4]; x0 += 8;
            if constexpr (decltype(wide)::value) { a[1] = *x1; a[3] = x1[4]; x1 += 8; }
            else { a[1] = a[0]; a[3] = a[2]; }
            asm volatile("cp.async.wait_group %0;" :: "n"(RING - 2) : "memory");
            __syncwarp();
            const uint32_t at = slot(j);
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t v[8], w[4];
                lane_states<K2>(lds(get0 + at + t * TW * 4), lds(get1 + at + t * TW * 4), lds(get2 + at + t * TW * 4), lw, v);
#pragma unroll
                for (int q = 0; q < 4; ++q) w[q] = decode2(v[2 * q], v[2 * q + 1]);
                mma16816(acc[t][0], a, w);
                mma16816(acc[t][1], a, w + 2);
            }
            __syncwarp(); // every lane has read this slot: the next k tile may land in it
            fetch(j + RING - 1);
        }
    };
    if (M > 8) walk(Bool<true>{});
    else walk(Bool<false>{});
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int c = warp * 32 + t * 16 + h * 8 + 2 * t4;
            if (g < M) *(float2*)(red + g * 128 + c) = make_float2(acc[t][h][0], acc[t][h][1]);
            if (g + 8 < M) *(float2*)(red + (g + 8) * 128 + c) = make_float2(acc[t][h][2], acc[t][h][3]);
        }
    __syncthreads();
#if TF_DS_CARD_DENSE_BREAK == 4
    if (M == 9) red[8 * 128 + threadIdx.x] = 0.f;
    __syncthreads();
#endif
#if TF_DS_CARD_DENSE_BREAK == 2
    if (M > 2 && threadIdx.x < 128) red[threadIdx.x] = __uint_as_float(__float_as_uint(red[threadIdx.x]) ^ 1u);
    __syncthreads();
#endif

    if (SK == 1) {
        for (int r = warp; r < M; r += 4) {
            float v[4];
            const float4 u = *(const float4*)(red + r * 128 + 4 * lane);
            v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
            finish(L, v, lane, r, col0);
        }
        return;
    }
    // the splits' partials meet in Z; the block that completes a column block adds them in split order
    float* Z = (float*)L.Z;
    int* counters = (int*)L.counters;
    for (int r = warp; r < M; r += 4)
        *(float4*)(Z + ((size_t)split * M + r) * N + col0 + 4 * lane) = *(const float4*)(red + r * 128 + 4 * lane);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(counters + nb, 1) == SK - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int r = warp; r < M; r += 4) {
        const float* z = Z + (size_t)r * N + col0 + 4 * lane;
        float v[4];
        const float4 u = __ldcg((const float4*)z);
        v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
        for (int q = 1; q < SK; ++q) {
            const float4 w = __ldcg((const float4*)(z + (size_t)q * M * N));
            v[0] += w.x; v[1] += w.y; v[2] += w.z; v[3] += w.w;
        }
        finish(L, v, lane, r, col0);
    }
    if (args.discard) { // the partials are dead: drop their L2 lines instead of writing them back (linear_grouped.cu)
        __syncthreads();
        for (int i = threadIdx.x; i < SK * M * 4; i += 128) {
            const float* z = Z + (size_t)(i >> 2) * N + col0 + (i & 3) * 32;
            asm volatile("discard.global.L2 [%0], 128;" :: "l"(z) : "memory");
        }
    }
    if (threadIdx.x == 0) counters[nb] = 0; // every block of the column block has arrived
    if constexpr (PAIR) {
        if (li != args.n - 1) { // its 128 columns are in rxh: count them for the split that reads them
            __threadfence();
            __syncthreads();
            const tf_ds_exl3_glayer& R = args.l[args.n - 1];
            if (threadIdx.x == 0) {
                __threadfence();
                atomicAdd(ctl + 2 + (L.roff + col0) / (R.K / R.SK), 1);
            }
        }
    }
}

}  // namespace tf_ds_card_dense
#endif
