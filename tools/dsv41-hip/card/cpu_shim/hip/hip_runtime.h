/* Only for tests: what card_fill.hip, fill_stand.hip and fill_test.cpp use of HIP, on the host's CPU. kernels.cpp runs a block's
 * threads as fibers of one CPU thread and several blocks at a time. It shows the kernels' logic, places and waits, not
 * gfx1151's memory ordering nor its times. */
#pragma once
#include <stddef.h>
#include <stdint.h>

/* a kernel by its symbol, whole, before it returns: 0, or what went wrong (kernels.cpp). args: addresses of the values */
extern "C" int tf_cpu_launch(const char* symbol, uint32_t grid, uint32_t block, void* const* args);
/* the bytes of its arguments, 0 at the end; null: no such kernel */
extern "C" const uint8_t* tf_cpu_sizes(const char* symbol);

#ifdef TF_CPU_KERNELS
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(n)
#define __shared__ static thread_local
#define __HIP_MEMORY_SCOPE_SYSTEM 0
#define __HIP_MEMORY_SCOPE_AGENT 1
#define __hip_atomic_load(p, order, scope) __atomic_load_n(p, order)
#define __hip_atomic_store(p, v, order, scope) __atomic_store_n(p, v, order)
#define __hip_atomic_fetch_add(p, v, order, scope) __atomic_fetch_add(p, v, order)
#define __builtin_amdgcn_s_sleep(n) tf_cpu_sleep(n)
#define __threadfence_system() __atomic_thread_fence(__ATOMIC_SEQ_CST)
struct alignas(8) uint2 { uint32_t x, y; };
struct tf_cpu_dim { uint32_t x, y, z; };
extern thread_local tf_cpu_dim blockIdx, threadIdx, gridDim;
void __syncthreads();
void tf_cpu_sleep(int n);
uint64_t wall_clock64(); /* 10 ns a tick */
#else
/* the host's calls: a stream is a thread that runs its launches in order */
#include <string.h>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
typedef int hipError_t;
typedef const std::string* hipFunction_t;
typedef int hipModule_t;
struct tf_cpu_stream {
    std::mutex m; std::condition_variable c; std::deque<std::function<int()>> q; bool busy = false; int err = 0;
    tf_cpu_stream() { std::thread([this] { for (;;) {
        std::function<int()> f;
        { std::unique_lock<std::mutex> l(m); c.wait(l, [&] { return !q.empty(); }); f = q.front(); q.pop_front(); busy = true; }
        const int e = f(); { std::lock_guard<std::mutex> l(m); busy = false; if (e) err = e; } c.notify_all(); } }).detach(); }
};
typedef tf_cpu_stream* hipStream_t;
struct hipDeviceProp_t { char name[256]; char gcnArchName[256]; };
#define hipHostRegisterMapped 0
static inline const char* hipGetErrorString(hipError_t e) { return e == 1 ? "no such kernel" : e == 2 ? "some threads of a block returned, others wait at a barrier" : "?"; }
static inline hipError_t hipInit(unsigned) { return 0; }
static inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* p, int) { strcpy(p->name, "this CPU"); strcpy(p->gcnArchName, "no GPU"); return 0; }
static inline hipError_t hipHostRegister(void*, size_t, unsigned) { return 0; }
static inline hipError_t hipHostUnregister(void*) { return 0; }
static inline hipError_t hipHostGetDevicePointer(void** d, void* p, unsigned) { *d = p; return 0; }
static inline hipError_t hipModuleLoad(hipModule_t* m, const char*) { *m = 0; return 0; }
static inline hipError_t hipModuleGetFunction(hipFunction_t* f, hipModule_t, const char* n) { *f = new std::string(n); return tf_cpu_sizes(n) ? 0 : 1; }
static inline hipError_t hipStreamCreate(hipStream_t* s) { *s = new tf_cpu_stream; return 0; }
static inline hipError_t hipStreamSynchronize(hipStream_t s) { std::unique_lock<std::mutex> l(s->m); s->c.wait(l, [&] { return s->q.empty() && !s->busy; }); return s->err; }
static inline hipError_t hipMalloc(void** p, size_t n) { *p = aligned_alloc(4096, (n + 4095) / 4096 * 4096); return *p ? 0 : 3; }
static inline hipError_t hipMemset(void* p, int v, size_t n) { memset(p, v, n); return 0; }
static inline hipError_t hipMemcpyDtoH(void* d, void* s, size_t n) { memcpy(d, s, n); return 0; }
static inline hipError_t hipModuleLaunchKernel(hipFunction_t f, unsigned gx, unsigned, unsigned, unsigned bx, unsigned, unsigned, unsigned, hipStream_t s, void** a, void**) {
    std::deque<std::string> v; // the values, copied now as HIP does
    const uint8_t* z = tf_cpu_sizes(f->c_str());
    for (int i = 0; z[i]; ++i) v.emplace_back((const char*)a[i], z[i]);
    { std::lock_guard<std::mutex> l(s->m); s->q.push_back([f, gx, bx, v]() mutable { alignas(16) uint64_t w[16]; void* p[16]; int n = 0; for (auto& x : v) { memcpy(&w[n], x.data(), x.size()); p[n] = &w[n]; ++n; } return tf_cpu_launch(f->c_str(), gx, bx, p); }); }
    s->c.notify_all(); return 0;
}
#endif
