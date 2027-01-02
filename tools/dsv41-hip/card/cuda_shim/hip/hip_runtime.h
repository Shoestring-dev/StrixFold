/* Only for tests: what card.hip, stand.hip and card_test.cpp use of HIP, in CUDA's words, so the same sources run on an
 * NVIDIA card (build.sh cuda). It shows the kernels' logic and data, not gfx1151's memory ordering. */
#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define __HIP_MEMORY_SCOPE_SYSTEM 0
#define __HIP_MEMORY_SCOPE_AGENT 1
#define __builtin_amdgcn_s_sleep(n) ((void)0)
template <class T> __device__ __forceinline__ T __hip_atomic_load(const T* p, int order, int) {
    const T v = *(const volatile T*)p;
    if (order != __ATOMIC_RELAXED) __threadfence_system();
    return v;
}
template <class T, class V> __device__ __forceinline__ void __hip_atomic_store(T* p, V v, int order, int) {
    if (order != __ATOMIC_RELAXED) __threadfence_system();
    *(volatile T*)p = (T)v;
    __threadfence_system();
}
__device__ __forceinline__ uint32_t __hip_atomic_fetch_add(uint32_t* p, uint32_t v, int, int) {
    __threadfence();
    const uint32_t n = atomicAdd(p, v);
    __threadfence();
    return n;
}
__device__ __forceinline__ uint64_t wall_clock64() {  // 10 ns a tick
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t / 10;
}
#else
#include <cuda.h>
typedef CUresult hipError_t;
typedef CUmodule hipModule_t;
typedef CUfunction hipFunction_t;
typedef CUstream hipStream_t;
struct hipDeviceProp_t { char name[256]; char gcnArchName[256]; };
#define hipHostRegisterMapped CU_MEMHOSTREGISTER_DEVICEMAP
static inline const char* hipGetErrorString(hipError_t e) { const char* s = "?"; cuGetErrorString(e, &s); return s; }
static inline hipError_t hipInit(unsigned f) {
    CUdevice d; CUcontext c; hipError_t e;
    if ((e = cuInit(f)) || (e = cuDeviceGet(&d, 0)) || (e = cuDevicePrimaryCtxRetain(&c, d))) return e;
    return cuCtxSetCurrent(c);
}
static inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* p, int) { p->gcnArchName[0] = 0; __builtin_strcpy(p->gcnArchName, "CUDA"); return cuDeviceGetName(p->name, 256, 0); }
static inline hipError_t hipHostRegister(void* p, size_t n, unsigned f) { return cuMemHostRegister(p, n, f); }
static inline hipError_t hipHostGetDevicePointer(void** d, void* p, unsigned f) { return cuMemHostGetDevicePointer((CUdeviceptr*)d, p, f); }
static inline hipError_t hipModuleLoad(hipModule_t* m, const char* p) { return cuModuleLoad(m, p); }
static inline hipError_t hipModuleGetFunction(hipFunction_t* f, hipModule_t m, const char* n) { return cuModuleGetFunction(f, m, n); }
static inline hipError_t hipStreamCreate(hipStream_t* s) { return cuStreamCreate(s, 0); }
static inline hipError_t hipStreamSynchronize(hipStream_t s) { return cuStreamSynchronize(s); }
static inline hipError_t hipMalloc(void** p, size_t n) { return cuMemAlloc((CUdeviceptr*)p, n); }
static inline hipError_t hipMemset(void* p, int v, size_t n) { return cuMemsetD8((CUdeviceptr)p, (unsigned char)v, n); }
static inline hipError_t hipMemcpyDtoH(void* d, void* s, size_t n) { return cuMemcpyDtoH(d, (CUdeviceptr)s, n); }
static inline hipError_t hipModuleLaunchKernel(hipFunction_t f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned sh, hipStream_t s, void** a, void** x) {
    return cuLaunchKernel(f, gx, gy, gz, bx, by, bz, sh, s, a, x);
}
#endif
