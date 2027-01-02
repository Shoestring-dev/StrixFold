// Test only: the index scores by other arithmetic than index.cu's. A block a (row, 256 keys), a thread a key.
//   out64  the fp64 value of sum_h relu(q_h . k) w_h
//   bound  the fp32 error bound t_index.py of the HIP kernels grants it (score_ref)
//   hip    [2]: gfx1151's _index_score (aux_index_dec.hip Order A): WMMA chains of v_dot2 (finite values only), the head tree, fma side mask 0 and `sides`
//   inexact: heads whose WMMA chain differs from the exact dot
#include <cuda_runtime.h>
#include <stdint.h>
__device__ __forceinline__ int ex(float v) { return max((__float_as_int(v) >> 23) & 255, 1); }
__device__ __forceinline__ float flush(float v) { return (__float_as_int(v) & 0x7f800000) ? v : 0.f; }   // a bf16 subnormal counts as 0
__device__ __forceinline__ int64_t term(double v, double up, bool frame) {   // truncated onto the grid; an opposing one ~m
    const double x = v * up;
    const int64_t m = (int64_t)fabs(x);
    const bool opp = signbit(v) != frame;
    return v == 0 ? 0 : opp ? ~m : m;
}
__device__ __forceinline__ int lead(double v) { return v == 0 ? -1024 : (int)((__double2hiint(v) >> 20) & 2047) - 1023; }
__device__ float dot2(float a0, float b0, float a1, float b1, float s) {
    a0 = flush(a0); b0 = flush(b0); a1 = flush(a1); b1 = flush(b1); s = flush(s);
    const double p0 = (double)a0 * b0, p1 = (double)a1 * b1;
    if (p0 == 0 && p1 == 0 && s == 0) return 0.f;
    const int g0 = p0 != 0 ? ex(a0) + ex(b0) - 254 : -1024, g1 = p1 != 0 ? ex(a1) + ex(b1) - 254 : -1024;
    const int grid = max(max(g0, g1) - 24, max(max(lead(s), lead(p0)), lead(p1)) - 26);
    const bool neg = signbit(s);
    const double up = exp2((double)-grid);
    const int64_t t = term(s, up, neg) + term(p0, up, neg) + term(p1, up, neg);
    const double r = (double)t * exp2((double)grid);
    return flush((float)(neg ? -r : r));
}
struct RefArgs { uint64_t q, k, ks, w, vis, base, cblk, out64, bound, hip, inexact; int rows, n, sides, pad; };
extern "C" __global__ void ref_scores(RefArgs a) {
    const int r = blockIdx.y;
    const int64_t j = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (j >= a.n) return;
    double* o64 = (double*)a.out64 + (int64_t)r * a.n + j;
    float* oh = (float*)a.hip + ((int64_t)r * a.n + j) * 2;
    int64_t t = j;
    if (a.cblk) { const int b = ((const int*)a.cblk)[(int64_t)r * 2048 + j / 8]; t = b < 0 ? (int64_t)1 << 40 : (int64_t)b * 8 + j % 8; }
    if (t >= ((const int64_t*)a.vis)[r]) { *o64 = -INFINITY; oh[0] = oh[1] = -INFINITY; return; }
    const int64_t kt = ((const int64_t*)a.base)[r] + t;
    float k[128];
    const uint8_t* c = (const uint8_t*)a.k + kt * 64;
    static const __device__ float mag[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (int i = 0; i < 128; ++i) {
        const int n = i < 64 ? c[i] & 15 : c[i - 64] >> 4;
        k[i] = (n & 8 ? -mag[n & 7] : mag[n & 7]) * __int_as_float((int)((const uint8_t*)a.ks)[kt * 4 + i / 32] << 23);
    }
    const uint16_t *q = (const uint16_t*)a.q + (int64_t)r * 4096, *w = (const uint16_t*)a.w + (int64_t)r * 32;
    double sum = 0, bnd = 0, terms = 0;
    float d[32], wf[32];
    int bad = 0;
    for (int h = 0; h < 32; ++h) {
        double e = 0, mag2 = 0;
        float s = 0;
        for (int i = 0; i < 128; i += 2) {
            const float q0 = __uint_as_float((uint32_t)q[h * 128 + i] << 16), q1 = __uint_as_float((uint32_t)q[h * 128 + i + 1] << 16);
            e += (double)q0 * k[i] + (double)q1 * k[i + 1];
            mag2 += fabs((double)q0 * k[i]) + fabs((double)q1 * k[i + 1]);
            s = dot2(k[i], q0, k[i + 1], q1, s);
        }
        wf[h] = __uint_as_float((uint32_t)w[h] << 16);
        bad += e != (double)s;
        d[h] = fmaxf(s, 0.f);
        sum += fmax(e, 0.) * wf[h];
        bnd += fabs((double)wf[h]) * mag2;
        terms += fmax(e, 0.) * fabs((double)wf[h]);
    }
    *o64 = sum;
    const double u = exp2(-24.);
    ((double*)a.bound)[(int64_t)r * a.n + j] = 128 * u / (1 - 128 * u) * bnd + 34 * u / (1 - 34 * u) * terms;
    if (bad) atomicAdd((unsigned*)a.inexact, (unsigned)bad);
    for (int v = 0; v < 2; ++v) {
        const bool hi = v && (a.sides >> ((j & 15) >> 1) & 1);
        float p[16];
        for (int h = 0; h < 16; ++h) p[h] = hi ? fmaf(d[h + 16], wf[h + 16], d[h] * wf[h]) : fmaf(d[h], wf[h], d[h + 16] * wf[h + 16]);
        for (int o = 8; o; o >>= 1) for (int h = 0; h < o; ++h) p[h] = p[h] + p[h + o];
        oh[v] = p[0];
    }
}
