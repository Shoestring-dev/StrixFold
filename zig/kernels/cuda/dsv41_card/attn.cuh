// attn.cu's pieces: formats as tri_kernels.py converts them, tensor-core instructions, EXL3's input rotation
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "attn.h"

#define TF_FN __device__ __forceinline__

namespace tf_attn {

template <class T> TF_FN T* gp(uint64_t a) { return reinterpret_cast<T*>(a); }

TF_FN uint32_t prmt(uint32_t lo, uint32_t hi, uint32_t sel) {  // generic mode: a selector nibble's bit 3 replicates the byte's sign
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(lo), "r"(hi), "r"(sel));
    return d;
}

// fp32 -> bf16 bits, round to nearest even; the pair (lo, hi) of bf16 bits from two fp32
TF_FN uint32_t bf16_bits(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
TF_FN float bf16_rn(float f) { return __bfloat162float(__float2bfloat16_rn(f)); }
TF_FN uint32_t pack_bf16(float a, float b) { return bf16_bits(a) | (bf16_bits(b) << 16); }
TF_FN uint32_t pack_f16(float a, float b) {
    return (uint32_t)__half_as_ushort(__float2half_rn(a)) | ((uint32_t)__half_as_ushort(__float2half_rn(b)) << 16);
}
TF_FN float lo_bf16(uint32_t u) { return __uint_as_float(u << 16); }
TF_FN float hi_bf16(uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }
TF_FN float lo_f16(uint32_t u) { return __half2float(__ushort_as_half((unsigned short)u)); }
TF_FN float hi_f16(uint32_t u) { return __half2float(__ushort_as_half((unsigned short)(u >> 16))); }

TF_FN half2 as_half2(uint32_t u) {
    return __halves2half2(__ushort_as_half((unsigned short)u), __ushort_as_half((unsigned short)(u >> 16)));
}

// ---- FP4 (E2M1 codes, E4M3 or power-of-two block scales) and FP8 ----

// E4M3 (fn) code of f in [0, 448], round to nearest even
TF_FN uint32_t e4m3_code(float f) {
    const int32_t fb = __float_as_int(f);
    const int32_t sub = __float_as_int(__fadd_rn(f, 16384.0f)) - (141 << 23);                  // below 2^-6: steps of 2^-9
    int32_t nor = (fb + (-120 << 23) + 0x7FFFF + ((fb >> 20) & 1)) >> 20;
    if (nor >= 0x7F) nor = 0x7E;
    return (uint32_t)(fb >= (1087 << 20) ? 0x7E : fb < (121 << 23) ? sub : nor);
}
TF_FN float e4m3_value(uint32_t c) {  // a code of 0 .. 0x7E
    const uint32_t e = c >> 3, m = c & 7;
    return e == 0 ? __fmul_rn((float)m, 0.001953125f) : __uint_as_float(((e + 120) << 23) | (m << 20));
}
TF_FN float e4m3_rt(float x) {  // x in [-448, 448] through E4M3, the sign kept
    return copysignf(e4m3_value(e4m3_code(fabsf(x))), x);
}
// An E4M3 byte as fp16 bits, exactly
TF_FN uint32_t e4m3_f16(uint32_t c) {
    const uint32_t a = c & 0x7F;
    uint32_t h = a >= 8 ? (a + 64) << 7 : __half_as_ushort(__float2half_rn(__fmul_rn((float)a, 0.001953125f)));
    if (a == 0x7F) h = 0x7E00;
    return h | ((c & 0x80) << 8);
}
// 2^ceil(log2 v)'s biased exponent, v > 0 and normal
TF_FN uint32_t pow2_ceil_exp(float v) {
    const uint32_t b = __float_as_uint(v);
    return ((b >> 23) & 0xFF) + ((b & 0x7FFFFF) != 0 ? 1 : 0);
}
// The magnitude index 0 .. 7 (0 .5 1 1.5 2 3 4 6) of t in [-6, 6]: nearest, ties to the even code
TF_FN uint32_t e2m1_index(float t) {
    const float a = fabsf(t);
    uint32_t i = (a > 0.25f) + (a > 0.75f) + (a > 1.25f) + (a > 1.75f) + (a > 2.5f) + (a > 3.5f) + (a > 5.0f);
    if (a == 0.75f || a == 1.75f || a == 3.5f) ++i;
    return i;
}
TF_FN float e2m1_value(uint32_t i) {
    return i < 2 ? 0.5f * (float)i : __uint_as_float((((i >> 1) + 126) << 23) | ((i & 1) << 22));
}
TF_FN float clamp6(float t) { return fminf(fmaxf(t, -6.0f), 6.0f); }

// Four packed bytes (j .. j + 3 low, j + 256 .. high) times their fp16 scales, exact: lo, hi are two bf16 pairs each
TF_FN void fp4_pairs(uint32_t w16, half2 slo, half2 shi, uint32_t& lo, uint32_t& hi) {
    const uint32_t mag = prmt(0x3E3C3800u, 0x46444240u, w16 & 0x7777u);  // the magnitudes' fp16 high bytes
    const uint32_t sgn = prmt(0x80808080u, 0x80808080u, w16);            // 0xFF for a negative code, else 0x80
    const uint32_t v = mag | ((sgn << 1) & 0x80808080u);
    const half2 a = __hmul2(as_half2((v & 0x00FF00FFu) << 8), slo), b = __hmul2(as_half2(v & 0xFF00FF00u), shi);
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    lo = prmt(__float_as_uint(fa.x), __float_as_uint(fa.y), 0x7632u);
    hi = prmt(__float_as_uint(fb.x), __float_as_uint(fb.y), 0x7632u);
}
// The eight exact bf16 products of an E4M3 scale with 0 .5 1 1.5 2 3 4 6, bytes apart: a prmt looks up four codes
struct Fp4Table {
    uint32_t lo0, lo1, hi0, hi1;
    TF_FN explicit Fp4Table(uint32_t scale) {
        const float s = lo_f16(e4m3_f16(scale));
        const uint32_t one = __float_as_uint(s) >> 16, k = one | (__float_as_uint(__fmul_rn(s, 1.5f)) & 0xFFFF0000u);  // 1, 1.5
        const uint32_t p01 = (one - 0x80u) << 16, p45 = k + 0x00800080u, p67 = k + 0x01000100u;                        // 0, .5; 2, 3; 4, 6
        lo0 = prmt(p01, k, 0x6420u);
        lo1 = prmt(p45, p67, 0x6420u);
        hi0 = prmt(p01, k, 0x7531u);
        hi1 = prmt(p45, p67, 0x7531u);
    }
    // x: four codes in the low nibbles of its bytes
    TF_FN void four(uint32_t x, uint32_t& a, uint32_t& b) const {
        const uint32_t m = x & 0x07070707u, c = prmt(m | (m >> 4), 0u, 0x4420u);  // nibbles c0 c1 c2 c3
        const uint32_t l = prmt(lo0, lo1, c), h = prmt(hi0, hi1, c) | ((x << 4) & 0x80808080u);
        a = prmt(l, h, 0x5140u);
        b = prmt(l, h, 0x7362u);
    }
};

// ---- tensor cores ----

// c[16 x 8] += a[16 x 16] b[16 x 8], fragments as PTX's mma.m16n8k16 (lane = 4 g + q)
TF_FN void mma(float (&c)[4], const uint32_t (&a)[4], const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// four 8 x 8 matrices of 16-bit values: lanes 8 m .. 8 m + 7 give matrix m's 16-byte rows; d[m] = (row g, 2q .. 2q + 1)
TF_FN void ldm(uint32_t (&d)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"((uint32_t)__cvta_generic_to_shared(p)) : "memory");
}
TF_FN void ldm_t(uint32_t (&d)[4], const void* p) {  // each matrix transposed: d[m] = (rows 2q .. 2q+1, column g)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"((uint32_t)__cvta_generic_to_shared(p)) : "memory");
}

// ---- EXL3's input rotation of 128 values over a warp ----
constexpr float HAD = 0.08838834764831845f;  // 1 / sqrt(128)

TF_FN void bfly(float& a, float& b) {
    const float s = __fadd_rn(a, b), d = __fsub_rn(a, b);
    a = s;
    b = d;
}
template <int N> TF_FN void bfly_lane(float (&v)[N], int lane, int m) {
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
        v[j] = (lane & m) ? __fsub_rn(o, v[j]) : __fadd_rn(v[j], o);
    }
}
// v, s: elements 4 lane + 0 .. 3
TF_FN void rot128(float (&v)[4], const float (&s)[4], int lane) {
    const float p1 = __fmul_rn(v[1], s[1]), p3 = __fmul_rn(v[3], s[3]);
    const float a = __fmaf_rn(v[0], s[0], p1), b = __fmaf_rn(v[0], s[0], -p1);
    const float c = __fmaf_rn(v[2], s[2], p3), d = __fmaf_rn(v[2], s[2], -p3);
    v[0] = a; v[1] = b; v[2] = c; v[3] = d;
    bfly(v[0], v[2]);
    bfly(v[1], v[3]);
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) bfly_lane(v, lane, m);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], HAD);
}
// re = fma(e, c, -(o s)), im = fma(e, s, o c), each rounded to bf16; the inverse, with s negated: im = fma(o, c, e s)
TF_FN void rope_pair(float& e, float& o, float c, float s) {
    const float re = __fmaf_rn(e, c, -__fmul_rn(o, s)), im = __fmaf_rn(e, s, __fmul_rn(o, c));
    e = bf16_rn(re);
    o = bf16_rn(im);
}

// A block's sum over its warps in a fixed order: butterfly in the warp, then warps 0, 1, ..; every thread gets it
template <int W> TF_FN float block_sum(float v, float* sh) {
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, m));
    if (W == 1) return v;
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    v = sh[0];
#pragma unroll
    for (int w = 1; w < W; ++w) v = __fadd_rn(v, sh[w]);
    return v;
}
}  // namespace tf_attn
