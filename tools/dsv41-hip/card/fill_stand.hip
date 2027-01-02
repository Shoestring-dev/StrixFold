/* fill_test.cpp's own kernels: a stand-in for router and experts, plain copies to compare the real kernels' times with, and work for a
 * second stream. */
#include <hip/hip_runtime.h>
#include <stdint.h>
typedef uint32_t probe16 __attribute__((vector_size(16)));

/* own [n, 5120] from every value of x bf16 [n, 5120], its place and the layer's key. Grid: n. */
extern "C" __global__ void __launch_bounds__(256) fill_test_stand(const uint16_t* x, uint32_t* own, uint32_t key) {
    for (uint32_t i = threadIdx.x; i < 5120; i += 256) {
        const uint32_t at = blockIdx.x * 5120 + i;
        own[at] = ((uint32_t)x[at] << 16 | x[at]) ^ (at * 2654435761u + key);
    }
}

/* 10 KiB a block: 128 threads of 16 bytes; 20 KiB: 256 of 16; 80 KiB: 256 of 8, a block for 8 rows of x */
extern "C" __global__ void __launch_bounds__(128) fill_test_copy16x128(probe16* d, const probe16* s) {
    const uint64_t at = (uint64_t)blockIdx.x * 640 + threadIdx.x;
    probe16 v[5];
#pragma unroll
    for (uint32_t c = 0; c < 5; ++c) v[c] = s[at + c * 128];
#pragma unroll
    for (uint32_t c = 0; c < 5; ++c) d[at + c * 128] = v[c];
}
extern "C" __global__ void __launch_bounds__(256) fill_test_copy16x256(probe16* d, const probe16* s) {
    const uint64_t at = (uint64_t)blockIdx.x * 1280 + threadIdx.x;
    probe16 v[5];
#pragma unroll
    for (uint32_t c = 0; c < 5; ++c) v[c] = s[at + c * 256];
#pragma unroll
    for (uint32_t c = 0; c < 5; ++c) d[at + c * 256] = v[c];
}
extern "C" __global__ void __launch_bounds__(256) fill_test_copy8x256(uint2* d, const uint2* s) {
    const uint64_t at = (uint64_t)blockIdx.x * 10240 + threadIdx.x;
    for (uint32_t r = 0; r < 8; ++r) {
        uint2 v[5];
#pragma unroll
        for (uint32_t c = 0; c < 5; ++c) v[c] = s[at + r * 1280 + c * 256];
#pragma unroll
        for (uint32_t c = 0; c < 5; ++c) d[at + r * 1280 + c * 256] = v[c];
    }
}

/* Work for the second stream: each block multiplies `n` times. */
extern "C" __global__ void __launch_bounds__(256) fill_test_busy(float* out, uint32_t n) {
    float v = (float)threadIdx.x;
    for (uint32_t i = 0; i < n; ++i) v = v * 0.999f + 1.0f;
    out[blockIdx.x * 256 + threadIdx.x] = v;
}
