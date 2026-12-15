/* w-tri: DeepSeek-V4.1 sparse attention with a sink for gfx1151 (wave32 WMMA), replacing the Triton _sparse_attn_part
 * (kernels.py at 222a9c0b) on the decode / verify path (split keys; the Triton merge kernels combine the partials)
 * and on the prompt path (one pass, the output directly). ADAPTER.md section 6: group "aux", one by-value struct
 * (tf_ds_aux_attn_args, abi.h), registered in registry.json.
 *
 * Split bf16-window / packed-FP4 chunk loops keep 0 scratch spills at 6 waves/SIMD (3 WG/WGP, 42.7 KB LDS),
 * replace 32x ds_load_u16 with bank-conflict-free 16x ds_load_b32 + DPP xor16<1> interleaved with S WMMA,
 * use branchless E4M3->fp16 scale decode, and pipeline PV B-fragment loads while maintaining 0-ULP exactness. */
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "abi.h"

typedef __bf16 tf_bf16x16 __attribute__((ext_vector_type(16)));
typedef float tf_f32x8 __attribute__((ext_vector_type(8)));

namespace {
constexpr int H = 32, HD = 512, CH = 16, WIN = 128, NWAVE = 8;

__device__ inline void lds_sync() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }

__device__ inline tf_f32x8 wmma(tf_bf16x16 a, tf_bf16x16 b, tf_f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

typedef uint32_t tf_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t tf_u32x2 __attribute__((ext_vector_type(2)));

#define TF_GLOBAL __attribute__((address_space(1)))
template <class T> __device__ inline TF_GLOBAL T* gp(uint64_t a) { return (TF_GLOBAL T*)a; }

__device__ inline tf_bf16x16 frag_row_g(const TF_GLOBAL __bf16* p) {
    const tf_u32x4 lo = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(p);
    const tf_u32x4 hi = *reinterpret_cast<const TF_GLOBAL tf_u32x4*>(p + 8);
    uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    tf_bf16x16 v;
    __builtin_memcpy(&v, w, 32);
    return v;
}

__device__ inline tf_bf16x16 frag_row(const __bf16* p) {
    const tf_u32x4 lo = *reinterpret_cast<const tf_u32x4*>(p);
    const tf_u32x4 hi = *reinterpret_cast<const tf_u32x4*>(p + 8);
    uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    tf_bf16x16 v;
    __builtin_memcpy(&v, w, 32);
    return v;
}

__device__ inline tf_bf16x16 frag_swz(const __bf16* p, int sw) {
    const tf_u32x4 lo = *reinterpret_cast<const tf_u32x4*>(p + 8 * sw);
    const tf_u32x4 hi = *reinterpret_cast<const tf_u32x4*>(p + 8 * (sw ^ 1));
    uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    tf_bf16x16 v;
    __builtin_memcpy(&v, w, 32);
    return v;
}

__device__ inline uint32_t pack_bf16(float a, float b) {
    __bf16 h[2] = {(__bf16)a, (__bf16)b};
    uint32_t u;
    __builtin_memcpy(&u, h, 4);
    return u;
}

// E4M3 (fn) byte -> fp16, exact and branchless for all 256 byte values
__device__ inline _Float16 e4m3_f16(uint32_t c) {
    const uint32_t a = c & 0x7Fu;
    const uint32_t norm = (a + 64u) << 7;
    const uint32_t sub = (__builtin_amdgcn_perm(0x23222120u, 0x1E1C1800u, a) & 0xFFu) << 8;
    uint32_t h = (a >= 8u) ? norm : sub;
    h = (a == 0x7Fu) ? 0x7E00u : h;
    const uint16_t bits = uint16_t(h | ((c & 0x80u) << 8));
    _Float16 out;
    __builtin_memcpy(&out, &bits, 2);
    return out;
}
}  // namespace

struct Bf16Load {
    tf_u32x4 w0, w1, w2, w3;
    int32_t valid;
};

struct Fp4Load {
    tf_u32x2 c0, c1;
    uint32_t s0, s1, s2, s3;
    int32_t valid;
};

template <int M> __device__ inline float xor16(float v) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 | M, 0xF, 0xF, false));
}

template <int M> __device__ inline uint32_t xor16_u32(uint32_t v) {
    return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x160 | M, 0xF, 0xF, false);
}

typedef _Float16 tf_h2 __attribute__((ext_vector_type(2)));

__device__ inline void fp4x4_bf16(uint32_t c, tf_h2 sc2, uint32_t& lo, uint32_t& hi) {
    const uint32_t hb = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, c & 0x07070707u) | ((c & 0x08080808u) << 4);
    const uint32_t p01 = __builtin_amdgcn_perm(0u, hb, 0x010C000Cu), p23 = __builtin_amdgcn_perm(0u, hb, 0x030C020Cu);
    tf_h2 a, b;
    __builtin_memcpy(&a, &p01, 4);
    __builtin_memcpy(&b, &p23, 4);
    a = a * sc2;
    b = b * sc2;
    lo = __builtin_amdgcn_perm(__float_as_uint((float)a.y), __float_as_uint((float)a.x), 0x07060302u);
    hi = __builtin_amdgcn_perm(__float_as_uint((float)b.y), __float_as_uint((float)b.x), 0x07060302u);
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6)))
void tf_ds_aux_sparse_attn_h32_d512(tf_ds_aux_attn_args a) {
    __shared__ __attribute__((aligned(32))) __bf16 kc[CH][HD + 8];
    __shared__ __attribute__((aligned(32))) __bf16 kt[HD][CH];
    __shared__ __attribute__((aligned(32))) __bf16 pc[H][CH];
    __shared__ __attribute__((aligned(16))) float sp[4][2][16][16];
    __shared__ float m_s[H], l_s[H], al_s[H];
    __shared__ int32_t kval[2][CH];

    const int r = blockIdx.x, split = blockIdx.z, splits = gridDim.z;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const bool ring = a.flags & 1, has_comp = a.flags & 2, packed = a.flags & 4, final_ = a.flags & 8,
               has_base = a.flags & 16;
    const TF_GLOBAL __bf16* q = gp<const __bf16>(a.q) + (int64_t)r * H * HD;
    const int64_t p = gp<const int64_t>(a.pos)[r];
    const int n_idx = has_comp ? (a.n_idx < 512 ? a.n_idx : 512) : 0;
    const int nchunks = WIN / CH + (n_idx + CH - 1) / CH;
    const int64_t rbase = has_base ? gp<const int64_t>(a.rbase)[r] : 0;
    const int64_t cbase = has_base && has_comp ? gp<const int64_t>(a.cbase)[r] : 0;
    // WLO: the first window position the row may read. A ring's keys below it are another request's (the replay cut):
    // masked as the gather path's wsrc begins there, so a based ring reads the same keys as a gather.
    const int64_t wlo = gp<const int64_t>(a.wlo)[0];
    if (tid < H) {
        m_s[tid] = -1e30f;
        l_s[tid] = 0.f;
    }
    const int s_mt = w & 1, s_kq = w >> 1;
    tf_bf16x16 qf[8];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) qf[ks] = frag_row_g(q + (s_mt * 16 + l16) * HD + s_kq * 128 + ks * 16);
    const int pv_mt = w >> 2, pv_n0 = (w & 3) * 8;
    tf_f32x8 acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = tf_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    __syncthreads();

    const int sn = tid >> 4, sj = tid & 15;
    const int odd = tid & 1;
    const int fp4_start = (has_comp && packed) ? (WIN / CH) : nchunks;

    auto idx_of = [&](int c) -> int64_t {
        if (c < WIN / CH || c >= nchunks) return -1;
        const int t = (c - WIN / CH) * CH + sn;
        return t < n_idx ? gp<const int64_t>(a.idx)[(int64_t)r * a.n_idx + t] : -1;
    };

    auto compute_s_and_transpose = [&]() {
        tf_f32x8 s0 = {0, 0, 0, 0, 0, 0, 0, 0}, s1 = s0;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int d = tid + half * 256;
            const int dpair = (tid & ~1) + half * 256;
            tf_u32x4* kr = reinterpret_cast<tf_u32x4*>(&kt[d][0]);
            const int sw = (d >> 2) & 1;
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const int ks = half * 4 + blk * 2;
                const int kb = blk * 8 + odd * 4;
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&kc[kb + 0][dpair]);
                const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&kc[kb + 1][dpair]);
                const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&kc[kb + 2][dpair]);
                const uint32_t u3 = *reinterpret_cast<const uint32_t*>(&kc[kb + 3][dpair]);
                s0 = wmma(qf[ks], frag_row(&kc[l16][s_kq * 128 + ks * 16]), s0);
                s1 = wmma(qf[ks + 1], frag_row(&kc[l16][s_kq * 128 + ks * 16 + 16]), s1);
                const uint32_t a0 = __builtin_amdgcn_perm(u1, u0, 0x05040100u);
                const uint32_t a1 = __builtin_amdgcn_perm(u3, u2, 0x05040100u);
                const uint32_t b0 = __builtin_amdgcn_perm(u1, u0, 0x07060302u);
                const uint32_t b1 = __builtin_amdgcn_perm(u3, u2, 0x07060302u);
                const uint32_t x0 = xor16_u32<1>(odd ? a0 : b0);
                const uint32_t x1 = xor16_u32<1>(odd ? a1 : b1);
                const uint32_t c0 = odd ? x0 : a0;
                const uint32_t c1 = odd ? x1 : a1;
                const uint32_t c2 = odd ? b0 : x0;
                const uint32_t c3 = odd ? b1 : x1;
                kr[sw ^ blk] = tf_u32x4{c0, c1, c2, c3};
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sp[s_kq][s_mt][2 * i + hi][l16] = s0[i] + s1[i];
    };

    auto compute_softmax = [&](int it) {
        const int h = tid >> 3, g = tid & 7, mt = h >> 4, hr = h & 15;
        typedef float f2 __attribute__((ext_vector_type(2)));
        f2 sp2[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) sp2[k] = *reinterpret_cast<const f2*>(&sp[k][mt][hr][2 * g]);
        float sv[2];
        const float m_old = m_s[h];
        float mx = m_old;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int n = 2 * g + u;
            const float d = ((sp2[0][u] + sp2[1][u]) + sp2[2][u]) + sp2[3][u];
            sv[u] = kval[it & 1][n] ? d * a.scale : -__builtin_inff();
            mx = fmaxf(mx, sv[u]);
        }
        mx = fmaxf(mx, xor16<1>(mx));
        mx = fmaxf(mx, xor16<2>(mx));
        mx = fmaxf(mx, xor16<4>(mx));
        const float p0 = expf(sv[0] - mx), p1 = expf(sv[1] - mx);
        float sum = p0 + p1;
        sum += xor16<1>(sum);
        sum += xor16<2>(sum);
        sum += xor16<4>(sum);
        reinterpret_cast<uint32_t*>(&pc[h][0])[(((g >> 2) ^ ((h >> 2) & 1)) << 2) | (g & 3)] = pack_bf16(p0, p1);
        if (g == 0) {
            const float alpha = expf(m_old - mx);
            l_s[h] = l_s[h] * alpha + sum;
            m_s[h] = mx;
            al_s[h] = alpha;
        }
    };

    auto compute_pv = [&]() {
        const int sw = (l16 >> 2) & 1;
        const tf_bf16x16 fa = frag_swz(&pc[pv_mt * 16 + l16][0], sw);
        float al[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) al[i] = al_s[pv_mt * 16 + 2 * i + hi];
        tf_bf16x16 fb0 = frag_swz(&kt[(pv_n0 + 0) * 16 + l16][0], sw);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            tf_bf16x16 fb_next;
            if (j + 1 < 8) fb_next = frag_swz(&kt[(pv_n0 + j + 1) * 16 + l16][0], sw);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[j][i] *= al[i];
            acc[j] = wmma(fa, fb0, acc[j]);
            if (j + 1 < 8) fb0 = fb_next;
        }
    };

    int c = split, it = 0;
    // Phase A: bf16 chunks (window chunks 0..7, and non-packed compressed picks if !packed)
    if (c < fp4_start) {
        int64_t pk_bf = -1;
        auto load_bf16 = [&](int cc, Bf16Load& kl) {
            int64_t row = -1;
            int is_comp = 0;
            if (cc < WIN / CH) {
                const int64_t wp = p - (WIN - 1) + cc * CH + sn;
                if (wp >= wlo) {
                    if (ring) row = wp % a.ring_size + rbase;
                    else row = wp - wlo + rbase;
                }
            } else {
                is_comp = 1;
                row = pk_bf >= 0 ? pk_bf + cbase : -1;
            }
            kl.valid = row >= 0;
            if (row < 0) return;
            const TF_GLOBAL tf_u32x4* src = reinterpret_cast<const TF_GLOBAL tf_u32x4*>(
                gp<const __bf16>(is_comp ? a.comp : a.wsrc) + row * HD);
            kl.w0 = src[sj];
            kl.w1 = src[sj + 16];
            kl.w2 = src[sj + 32];
            kl.w3 = src[sj + 48];
        };
        auto stage_bf16 = [&](int i, const Bf16Load& kl) {
            if ((tid & 15) == 0) kval[i & 1][sn] = kl.valid;
            tf_u32x4* dst = reinterpret_cast<tf_u32x4*>(&kc[sn][0]);
            if (!kl.valid) {
                const tf_u32x4 z = {0u, 0u, 0u, 0u};
                dst[sj] = z; dst[sj + 16] = z; dst[sj + 32] = z; dst[sj + 48] = z;
            } else {
                dst[sj] = kl.w0; dst[sj + 16] = kl.w1; dst[sj + 32] = kl.w2; dst[sj + 48] = kl.w3;
            }
        };
        Bf16Load bf_nxt;
        pk_bf = idx_of(c);
        load_bf16(c, bf_nxt);
        pk_bf = idx_of(c + splits);
        stage_bf16(it, bf_nxt);
        if (c + splits < fp4_start) load_bf16(c + splits, bf_nxt);
        pk_bf = idx_of(c + 2 * splits);
        lds_sync();
        for (; c < fp4_start; c += splits, ++it) {
            compute_s_and_transpose();
            lds_sync();
            compute_softmax(it);
            if (c + splits < fp4_start) {
                stage_bf16(it + 1, bf_nxt);
                if (c + 2 * splits < fp4_start) load_bf16(c + 2 * splits, bf_nxt);
                pk_bf = idx_of(c + 3 * splits);
            }
            lds_sync();
            compute_pv();
            lds_sync();
        }
    }

    // Phase B: packed FP4 pick chunks (c >= WIN/CH) — only 9 VGPRs for prefetch state, zero bf16 branches!
    if (c < nchunks) {
        int64_t pk = idx_of(c);
        auto load_fp4 = [&](Fp4Load& kl) {
            const int64_t row = pk >= 0 ? pk + cbase : -1;
            kl.valid = row >= 0;
            if (row < 0) return;
            const TF_GLOBAL uint8_t* codes = gp<const uint8_t>(a.comp) + row * (HD / 2);
            const TF_GLOBAL uint8_t* scales = gp<const uint8_t>(a.csc) + row * (HD / 16);
            kl.c0 = *reinterpret_cast<const TF_GLOBAL tf_u32x2*>(codes + 8 * sj);
            kl.c1 = *reinterpret_cast<const TF_GLOBAL tf_u32x2*>(codes + 8 * (sj + 16));
            kl.s0 = scales[sj / 2];
            kl.s1 = scales[(sj + 16) / 2];
            kl.s2 = scales[(sj + 32) / 2];
            kl.s3 = scales[(sj + 48) / 2];
        };
        auto stage_fp4 = [&](int i, const Fp4Load& kl) {
            if ((tid & 15) == 0) kval[i & 1][sn] = kl.valid;
            tf_u32x4* dst = reinterpret_cast<tf_u32x4*>(&kc[sn][0]);
            if (!kl.valid) {
                const tf_u32x4 z = {0u, 0u, 0u, 0u};
                dst[sj] = z; dst[sj + 16] = z; dst[sj + 32] = z; dst[sj + 48] = z;
            } else {
                const uint32_t cw[4] = {kl.c0.x, kl.c0.y, kl.c1.x, kl.c1.y};
                const uint32_t scb[4] = {kl.s0, kl.s1, kl.s2, kl.s3};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int sh = u >= 2 ? 4 : 0;
                    const _Float16 sc = e4m3_f16(scb[u]);
                    const tf_h2 sc2 = {sc, sc};
                    uint32_t r0, r1, r2, r3;
                    fp4x4_bf16(cw[2 * (u & 1)] >> sh, sc2, r0, r1);
                    fp4x4_bf16(cw[2 * (u & 1) + 1] >> sh, sc2, r2, r3);
                    dst[sj + 16 * u] = tf_u32x4{r0, r1, r2, r3};
                }
            }
        };
        Fp4Load fp4_nxt;
        load_fp4(fp4_nxt);
        pk = idx_of(c + splits);
        stage_fp4(it, fp4_nxt);
        if (c + splits < nchunks) load_fp4(fp4_nxt);
        pk = idx_of(c + 2 * splits);
        lds_sync();
        for (; c < nchunks; c += splits, ++it) {
            compute_s_and_transpose();
            lds_sync();
            compute_softmax(it);
            if (c + splits < nchunks) {
                stage_fp4(it + 1, fp4_nxt);
                if (c + 2 * splits < nchunks) load_fp4(fp4_nxt);
                pk = idx_of(c + 3 * splits);
            }
            lds_sync();
            compute_pv();
            lds_sync();
        }
    }

    if (final_) {
        const TF_GLOBAL float* sink = gp<const float>(a.sink);
        TF_GLOBAL __bf16* out = gp<__bf16>(a.out) + (int64_t)r * H * HD;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = pv_mt * 16 + 2 * i + hi;
            const float den = l_s[h] + expf(sink[h] - m_s[h]);
#pragma unroll
            for (int j = 0; j < 8; ++j) out[h * HD + (pv_n0 + j) * 16 + l16] = (__bf16)(acc[j][i] / den);
        }
        return;
    }
    TF_GLOBAL float* pm = gp<float>(a.pm);
    TF_GLOBAL float* pl = gp<float>(a.pl);
    TF_GLOBAL float* po = gp<float>(a.po);
    if (tid < H) {
        const int64_t base = ((int64_t)r * (H / 16) + tid / 16) * splits + split;
        pm[base * 16 + tid % 16] = m_s[tid];
        pl[base * 16 + tid % 16] = l_s[tid];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = pv_mt * 16 + 2 * i + hi;
        const int64_t base = ((int64_t)r * (H / 16) + h / 16) * splits + split;
#pragma unroll
        for (int j = 0; j < 8; ++j) po[(base * 16 + h % 16) * HD + (pv_n0 + j) * 16 + l16] = acc[j][i];
    }
}
