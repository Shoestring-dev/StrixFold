// Isolated bank-layout experiment, not an engine kernel or an inference performance claim.
// Same dependent f16->f32 WMMA chain, operands, register clobbers and exact accumulation order.
// Bank-conflict motivation: https://github.com/llvm/llvm-project/issues/204254 (2026-06-16).
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(x) do { hipError_t e=(x); if(e!=hipSuccess) {fprintf(stderr,"%s: %s\n",#x,hipGetErrorString(e));exit(1);} } while(0)
__global__ __launch_bounds__(32) void conflicting(float *out) {
    float value;
    asm volatile(
        "v_mov_b32 v32, 0x3c003c00\n\t"
        "v_mov_b32 v33, 0x3c003c00\n\t"
        "v_mov_b32 v34, 0x3c003c00\n\t"
        "v_mov_b32 v35, 0x3c003c00\n\t"
        "v_mov_b32 v36, 0x3c003c00\n\t"
        "v_mov_b32 v37, 0x3c003c00\n\t"
        "v_mov_b32 v38, 0x3c003c00\n\t"
        "v_mov_b32 v39, 0x3c003c00\n\t"
        "v_mov_b32 v40, 0x3c003c00\n\t"
        "v_mov_b32 v41, 0x3c003c00\n\t"
        "v_mov_b32 v42, 0x3c003c00\n\t"
        "v_mov_b32 v43, 0x3c003c00\n\t"
        "v_mov_b32 v44, 0x3c003c00\n\t"
        "v_mov_b32 v45, 0x3c003c00\n\t"
        "v_mov_b32 v46, 0x3c003c00\n\t"
        "v_mov_b32 v47, 0x3c003c00\n\t"
        "v_mov_b32 v48, 0\n\t"
        "v_mov_b32 v49, 0\n\t"
        "v_mov_b32 v50, 0\n\t"
        "v_mov_b32 v51, 0\n\t"
        "v_mov_b32 v52, 0\n\t"
        "v_mov_b32 v53, 0\n\t"
        "v_mov_b32 v54, 0\n\t"
        "v_mov_b32 v55, 0\n\t"
        "s_mov_b32 s40, 64\n\t"
        "1:\n\t"
        ".rept 256\n\t"
        "v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]\n\t"
        ".endr\n\t"
        "s_sub_u32 s40, s40, 1\n\t"
        "s_cmp_lg_u32 s40, 0\n\t"
        "s_cbranch_scc1 1b\n\t"
        "v_mov_b32 %0, v48\n\t"
        : "=v"(value) : : "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55", "v56", "v57", "s40", "scc", "memory");
    out[threadIdx.x] = value;
}
__global__ __launch_bounds__(32) void separated(float *out) {
    float value;
    asm volatile(
        "v_mov_b32 v32, 0x3c003c00\n\t"
        "v_mov_b32 v33, 0x3c003c00\n\t"
        "v_mov_b32 v34, 0x3c003c00\n\t"
        "v_mov_b32 v35, 0x3c003c00\n\t"
        "v_mov_b32 v36, 0x3c003c00\n\t"
        "v_mov_b32 v37, 0x3c003c00\n\t"
        "v_mov_b32 v38, 0x3c003c00\n\t"
        "v_mov_b32 v39, 0x3c003c00\n\t"
        "v_mov_b32 v41, 0x3c003c00\n\t"
        "v_mov_b32 v42, 0x3c003c00\n\t"
        "v_mov_b32 v43, 0x3c003c00\n\t"
        "v_mov_b32 v44, 0x3c003c00\n\t"
        "v_mov_b32 v45, 0x3c003c00\n\t"
        "v_mov_b32 v46, 0x3c003c00\n\t"
        "v_mov_b32 v47, 0x3c003c00\n\t"
        "v_mov_b32 v48, 0x3c003c00\n\t"
        "v_mov_b32 v50, 0\n\t"
        "v_mov_b32 v51, 0\n\t"
        "v_mov_b32 v52, 0\n\t"
        "v_mov_b32 v53, 0\n\t"
        "v_mov_b32 v54, 0\n\t"
        "v_mov_b32 v55, 0\n\t"
        "v_mov_b32 v56, 0\n\t"
        "v_mov_b32 v57, 0\n\t"
        "s_mov_b32 s40, 64\n\t"
        "1:\n\t"
        ".rept 256\n\t"
        "v_wmma_f32_16x16x16_f16 v[50:57], v[32:39], v[41:48], v[50:57]\n\t"
        ".endr\n\t"
        "s_sub_u32 s40, s40, 1\n\t"
        "s_cmp_lg_u32 s40, 0\n\t"
        "s_cbranch_scc1 1b\n\t"
        "v_mov_b32 %0, v50\n\t"
        : "=v"(value) : : "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55", "v56", "v57", "s40", "scc", "memory");
    out[threadIdx.x] = value;
}
int main() {
    hipDeviceProp_t prop{}; CHECK(hipGetDeviceProperties(&prop,0));
    float *out=nullptr; CHECK(hipMalloc(&out,32*sizeof(float)));
    hipEvent_t begin,end; CHECK(hipEventCreate(&begin)); CHECK(hipEventCreate(&end));
    std::vector<float> timings[2];
    for(int rep=0;rep<54;++rep) for(int turn=0;turn<2;++turn) {
        int mode=(rep+turn)%2;
        CHECK(hipEventRecord(begin));
        if(mode) separated<<<1,32>>>(out); else conflicting<<<1,32>>>(out);
        CHECK(hipGetLastError()); CHECK(hipEventRecord(end)); CHECK(hipEventSynchronize(end));
        float ms=0;CHECK(hipEventElapsedTime(&ms,begin,end));
        float host[32];CHECK(hipMemcpy(host,out,sizeof(host),hipMemcpyDeviceToHost));
        for(float x:host) if(x!=262144.0f) {fprintf(stderr,"Wrong WMMA output: %g\n",x);return 2;}
        if(rep>=4) timings[mode].push_back(ms);
    }
    printf("{\"schema\":\"strixfold-wmma-bank-probe/1\",\"arch\":\"%s\",\"passed\":true,\"wmma_per_launch\":16384,\"modes\":[",prop.gcnArchName);
    for(int mode=0;mode<2;++mode) {
        auto sorted=timings[mode];std::sort(sorted.begin(),sorted.end());
        printf("%s{\"name\":\"%s\",\"median_ms\":%.9g,\"min_ms\":%.9g,\"max_ms\":%.9g,\"samples_ms\":[",mode?",":"",mode?"separated":"conflicting",(sorted[24]+sorted[25])/2,sorted.front(),sorted.back());
        for(size_t i=0;i<timings[mode].size();++i)printf("%s%.9g",i?",":"",timings[mode][i]);
        printf("]}");
    }
    printf("]}\n"); CHECK(hipEventDestroy(begin));CHECK(hipEventDestroy(end));CHECK(hipFree(out));
}
