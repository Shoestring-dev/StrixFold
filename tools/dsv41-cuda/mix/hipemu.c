/* The served HIP arithmetic of a sublayer's entry (coll.hip collect_hc_mix_part / collect_hc_row, aux_hc.hip hc_finish) on
 * the CPU, one row, written from those kernels: the same fused operations in the same order. gfx1151's v_sqrt_f32 and
 * v_exp_f32 are only within an ulp; here they are correctly rounded and then moved by `ds` / `de` ulps, to see how much
 * that can matter. gcc -O2 -mfma -ffp-contract=off -shared -fPIC -o hipemu.so hipemu.c -lm */
#include <math.h>
#include <stdint.h>
#include <string.h>
enum { D = 5120, WIDE = 20480, NB = 40, KB = 512 };
static uint32_t u(float f) { uint32_t r; memcpy(&r, &f, 4); return r; }
static float f_(uint32_t v) { float r; memcpy(&r, &v, 4); return r; }
static float up(uint16_t b) { return f_((uint32_t)b << 16); }
static uint16_t rne(float f) { if (f != f) return 0x7fff; uint32_t v = u(f); return (v + 0x7fff + ((v >> 16) & 1)) >> 16; }
static float ulps(float f, int d) { return f_(u(f) + d); }
static float hsqrt(float x, int d) { return ulps(sqrtf(x), d); }
static float hexp(float x, int d) {   /* triton_exp: exp2(x log2 e), the product rounded */
    const float k = f_(0x3fb8aa3bu); const int sub = k * x < -126.f;
    return ldexpf(ulps((float)exp2((double)fmaf(x, k, sub ? 64.f : 0.f)), d), sub ? -64 : 0);
}
static float warp(const float *v) {
    float a[32], b[32]; memcpy(a, v, 128);
    for (int s = 8; s; s >>= 1) { for (int i = 0; i < 32; i++) b[i] = ((i & 15) >= s ? a[i - s] : 0.f) + a[i]; memcpy(a, b, 128); }
    return a[31] + a[15];
}
void hip_site(const uint16_t *x, uint16_t *xo, const float *g0, const float *g1, float *post, float *comb, const float *fn, const float *scale,
              const float *base, const float *pre_in, float *pre_out, const uint16_t *nw, uint16_t *out, float *part, float eps, float hc_eps, int iters, int ds, int de) {
    if (g0) for (int c = 0; c < D; c++) {
        const float y = up(rne(g0[c] + g1[c])), x0 = up(x[c]), x1 = up(x[D + c]), x2 = up(x[2 * D + c]), x3 = up(x[3 * D + c]);
        for (int s = 0; s < 4; s++) xo[s * D + c] = rne(fmaf(post[s], y, fmaf(comb[12 + s], x3, fmaf(comb[8 + s], x2, fmaf(comb[s], x0, comb[4 + s] * x1)))));
    } else memcpy(xo, x, WIDE * 2);
    float cc[D], acc[8][32], sw[8];
    for (int c = 0; c < D; c++) cc[c] = up(rne(fmaf(pre_in[3], up(xo[3 * D + c]), fmaf(pre_in[2], up(xo[2 * D + c]), fmaf(pre_in[0], up(xo[c]), pre_in[1] * up(xo[D + c]))))));
    for (int t = 0; t < 256; t++) {
        float a[4] = {0};
        for (int c = 0; c < 5; c++) for (int e = 0; e < 4; e++) { const float v = cc[c * 1024 + t * 4 + e]; a[e] = fmaf(v, v, a[e]); }
        acc[t >> 5][t & 31] = (a[0] + a[1]) + (a[2] + a[3]);
    }
    for (int w = 0; w < 8; w++) sw[w] = warp(acc[w]);
    for (int m = 4; m; m >>= 1) { float n[8]; for (int i = 0; i < 8; i++) n[i] = sw[i] + sw[i ^ m]; memcpy(sw, n, 32); }
    const float rinv = 1.f / hsqrt(sw[0] / (float)D + eps, ds);
    for (int c = 0; c < D; c++) out[c] = rne(up(nw[c]) * (cc[c] * rinv));
    float mix[24] = {0}, ss = 0.f;
    for (int b = 0; b < NB; b++) {
        float dot[24] = {0}, sq[32][4] = {{0}};
        for (int t = 0; t < 4; t++) {
            float v[128]; for (int i = 0; i < 128; i++) v[i] = up(xo[b * KB + t * 128 + i]);
            for (int m = 0; m < 24; m++) {
                const float *w = fn + (size_t)m * WIDE + b * KB + t * 128; float l[32];
                for (int i = 0; i < 32; i++) l[i] = fmaf(w[4 * i], v[4 * i], w[4 * i + 1] * v[4 * i + 1]) + fmaf(w[4 * i + 2], v[4 * i + 2], w[4 * i + 3] * v[4 * i + 3]);
                dot[m] = dot[m] + warp(l);
            }
            for (int i = 0; i < 128; i++) sq[i >> 2][i & 3] = fmaf(v[i], v[i], sq[i >> 2][i & 3]);
        }
        float h[4];
        for (int q = 0; q < 4; q++) {   /* lanes 8 q .. 8 q + 7 */
            float r[2][8];
            for (int i = 0; i < 8; i++) { r[0][i] = sq[8 * q + i][0] + sq[8 * q + i][1]; r[1][i] = sq[8 * q + i][2] + sq[8 * q + i][3]; }
            for (int k = 0; k < 2; k++) for (int s = 4; s; s >>= 1) for (int i = 7; i >= s; i--) r[k][i] = r[k][i - s] + r[k][i];
            h[q] = r[0][7] + r[1][7];
        }
        const float sb = (h[0] + h[1]) + (h[2] + h[3]);
        memcpy(part + b * 32, dot, 96); part[b * 32 + 24] = sb;
        for (int m = 0; m < 24; m++) mix[m] += dot[m];
        ss += sb;
    }
    const float ir = 1.f / hsqrt(ss / (float)WIDE + eps, ds);
    for (int m = 0; m < 24; m++) mix[m] *= ir;
    float c[16];
    for (int i = 0; i < 4; i++) {
        pre_out[i] = 1.f / (1.f + hexp(-fmaf(scale[0], mix[i], base[i]), de)) + hc_eps;
        post[i] = 2.f * (1.f / (1.f + hexp(-fmaf(scale[1], mix[4 + i], base[4 + i]), de)));
        float cl[4]; for (int j = 0; j < 4; j++) cl[j] = fmaf(scale[2], mix[8 + 4 * i + j], base[8 + 4 * i + j]);
        const float mx = fmaxf(fmaxf(cl[0], cl[2]), fmaxf(cl[1], cl[3]));
        for (int j = 0; j < 4; j++) cl[j] = hexp(cl[j] - mx, de);
        const float r = (cl[0] + cl[2]) + (cl[1] + cl[3]);
        for (int j = 0; j < 4; j++) c[4 * i + j] = cl[j] / r + hc_eps;
    }
    for (int it = 0; it < iters; it++) {
        if (it) for (int i = 0; i < 4; i++) { const float r = (c[4 * i] + c[4 * i + 2]) + (c[4 * i + 1] + c[4 * i + 3]) + hc_eps; for (int j = 0; j < 4; j++) c[4 * i + j] /= r; }
        for (int j = 0; j < 4; j++) { const float r = (c[j] + c[8 + j]) + (c[4 + j] + c[12 + j]) + hc_eps; for (int i = 0; i < 4; i++) c[4 * i + j] /= r; }
    }
    memcpy(comb, c, 64);
}
