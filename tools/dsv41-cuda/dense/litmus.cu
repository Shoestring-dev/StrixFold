// Finding a stale L1 line after a wait, and dropping it: the pair kernel's hand-over (dense.cuh) alone. Every reader block
// has the words in its SM's L1 before the writer block stores them; it waits on a flag as the pair's reader does, then loads
// them again with plain loads. With the pair's fence no load may be old; without it some should be (else this proves nothing).
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e) { printf("ERR %s line %d\n", cudaGetErrorString(e), __LINE__); exit(2); } } while (0)
constexpr int WORDS = 512;
__device__ __forceinline__ int ld(const int* p) {
    int v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
template <bool FENCE>
__global__ void hand_over(int* rows, int* ctl, int* old, int value) { // ctl: [0] tickets, [1] readers with the words cached, [2] rows ready
    __shared__ int ticket;
    if (threadIdx.x == 0) ticket = atomicAdd(ctl, 1);
    __syncthreads();
    const int readers = gridDim.x - 1;
    if (ticket == 0) {
        if (threadIdx.x == 0) while (*(volatile int*)(ctl + 1) < readers) {}
        __syncthreads();
        for (int i = threadIdx.x; i < WORDS; i += 128) rows[i] = value;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) { __threadfence(); atomicAdd(ctl + 2, 1); }
        return;
    }
    int n = 0;
    for (int i = threadIdx.x; i < WORDS; i += 128) n += ld(rows + i) == value; // (0: not written yet)
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(ctl + 1, 1);
        while (*(volatile int*)(ctl + 2) < 1) {}
        if (FENCE) __threadfence();
    }
    __syncthreads();
    for (int i = threadIdx.x; i < WORDS; i += 128) n += ld(rows + i) != value;
    if (n) atomicAdd(old, n);
}
int main() {
    int *rows, *ctl, *old, n[2];
    CK(cudaMalloc(&rows, WORDS * 4)); CK(cudaMalloc(&ctl, 12)); CK(cudaMalloc(&old, 8));
    CK(cudaMemset(rows, 0, WORDS * 4)); CK(cudaMemset(old, 0, 8));
    const int LAUNCHES = 2000, BLOCKS = 65; // all resident at once: the writer waits for the 64 readers
    for (int i = 1; i <= LAUNCHES * 2; ++i) {
        CK(cudaMemset(ctl, 0, 12));
        if (i & 1) hand_over<true><<<BLOCKS, 128>>>(rows, ctl, old, i);
        else hand_over<false><<<BLOCKS, 128>>>(rows, ctl, old + 1, i);
        CK(cudaGetLastError());
    }
    CK(cudaMemcpy(n, old, 8, cudaMemcpyDeviceToHost));
    const long all = (long)LAUNCHES * (BLOCKS - 1) * WORDS;
    printf("litmus %ld loads after the wait: %d old with the pair's fence, %d old without it\n", all, n[0], n[1]);
    if (n[0]) printf("FAIL a load after the fence returned an old value\n");
    if (!n[1]) printf("litmus is blind here: no old value even without the fence\n");
    return n[0] != 0;
}
