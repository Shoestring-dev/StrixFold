/* card_test.cpp's stand-in for exl3_experts.decode: out fp32 [R, 5120] from every value take copied (x, pick, wts). Grid: the rows. */
#include <hip/hip_runtime.h>
#include <stdint.h>
struct card_test_pad { uint64_t w[31]; };  // an argument block as large as grouped_cp_fused's (280 bytes)
extern "C" __global__ void __launch_bounds__(256) card_test_stand(const uint16_t* x, const int32_t* pick, const float* wts, float* out, card_test_pad pad) {
    (void)pad;
    const uint32_t r = blockIdx.x;
    for (uint32_t i = threadIdx.x; i < 5120; i += 256) {
        const float a = __uint_as_float((uint32_t)x[r * 5120 + i] << 16) * wts[r * 6 + i % 6];
        out[r * 5120 + i] = a + (float)pick[r * 6 + i % 6];
    }
}
/* Work for the second stream: each block multiplies `n` times. */
extern "C" __global__ void __launch_bounds__(256) card_test_busy(float* out, uint32_t n) {
    float v = (float)threadIdx.x;
    for (uint32_t i = 0; i < n; ++i) v = v * 0.999f + 1.0f;
    out[blockIdx.x * 256 + threadIdx.x] = v;
}
