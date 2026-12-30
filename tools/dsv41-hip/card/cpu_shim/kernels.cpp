// card_fill.hip and fill_stand.hip as host code. A launch runs its blocks on four CPU threads (so four blocks are "resident" and wait
// at the same time); a block's threads are fibers that switch at __syncthreads(). No C++ library: Zig's tests link this too.
#define TF_CPU_KERNELS
#include <hip/hip_runtime.h>
#include <pthread.h>
#include <sched.h>
#include <setjmp.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <ucontext.h>
#include "../../../../zig/kernels/hip/dsv41/card_fill.hip"
#include "../fill_stand.hip"

thread_local tf_cpu_dim blockIdx, threadIdx, gridDim;
uint64_t wall_clock64() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 100000000u + (uint64_t)t.tv_nsec / 10; }
void tf_cpu_sleep(int n) { if (n < 64) { __builtin_ia32_pause(); return; } timespec t{0, 20000}; nanosleep(&t, nullptr); }

namespace {
struct Kernel { const char* name; uint8_t sizes[12]; void (*run)(void* const*); };
template <class T> T as(void* const* a, int i) { return *(T*)a[i]; }
const Kernel kernels[] = {
    {"tf_ds_card_fill_take", {8, 4, 4, 4, 8}, [](void* const* a) { tf_ds_card_fill_take(as<uint8_t*>(a, 0), as<uint32_t>(a, 1), as<uint32_t>(a, 2), as<uint32_t>(a, 3), as<uint2*>(a, 4)); }},
    {"tf_ds_card_fill_give", {8, 4, 4, 4, 4, 4, 8}, [](void* const* a) { tf_ds_card_fill_give(as<uint8_t*>(a, 0), as<uint32_t>(a, 1), as<uint32_t>(a, 2), as<uint32_t>(a, 3), as<uint32_t>(a, 4), as<uint32_t>(a, 5), as<const words*>(a, 6)); }},
    {"tf_ds_card_fill_back", {8, 8, 8}, [](void* const* a) { tf_ds_card_fill_back(as<uint8_t*>(a, 0), as<words*>(a, 1), as<words*>(a, 2)); }},
    {"fill_test_stand", {8, 8, 4}, [](void* const* a) { fill_test_stand(as<const uint16_t*>(a, 0), as<uint32_t*>(a, 1), as<uint32_t>(a, 2)); }},
    {"fill_test_copy16x128", {8, 8}, [](void* const* a) { fill_test_copy16x128(as<probe16*>(a, 0), as<const probe16*>(a, 1)); }},
    {"fill_test_copy16x256", {8, 8}, [](void* const* a) { fill_test_copy16x256(as<probe16*>(a, 0), as<const probe16*>(a, 1)); }},
    {"fill_test_copy8x256", {8, 8}, [](void* const* a) { fill_test_copy8x256(as<uint2*>(a, 0), as<const uint2*>(a, 1)); }},
    {"fill_test_busy", {8, 4}, [](void* const* a) { fill_test_busy(as<float*>(a, 0), as<uint32_t>(a, 1)); }},
};
const Kernel* find(const char* n) { for (const Kernel& k : kernels) if (!strcmp(k.name, n)) return &k; return nullptr; }

constexpr uint32_t MAX = 256;
constexpr size_t STACK = 32768;
struct Fiber { jmp_buf at; ucontext_t c; bool done; };
struct Launch { const Kernel* k; void* const* args; uint32_t grid, block, next; int err; };
struct Worker { Fiber f[MAX]; ucontext_t main; jmp_buf back; uint32_t now; const Launch* l; char* stacks; };
thread_local Worker* w;

void body() { // a fiber's life: one kernel thread after another, until its worker ends
    for (;;) {
        w->l->k->run(w->l->args);
        w->f[w->now].done = true;
        if (!_setjmp(w->f[w->now].at)) _longjmp(w->back, 1);
    }
}
void* work(void* p) {
    Launch* l = (Launch*)p;
    w = (Worker*)malloc(sizeof(Worker)); w->l = l; w->stacks = (char*)malloc(MAX * STACK);
    bool made = false;
    for (;;) {
        const uint32_t b = __atomic_fetch_add(&l->next, 1, __ATOMIC_RELAXED);
        if (b >= l->grid) break;
        blockIdx = {b, 0, 0}; gridDim = {l->grid, 1, 1};
        for (uint32_t i = 0; i < l->block; ++i) w->f[i].done = false;
        for (uint32_t done = 0; done == 0;) { // from barrier to barrier
            for (w->now = 0; w->now < l->block; ++w->now) {
                const uint32_t i = w->now;
                threadIdx = {i, 0, 0};
                if (_setjmp(w->back)) continue;
                if (made) _longjmp(w->f[i].at, 1);
                getcontext(&w->f[i].c); w->f[i].c.uc_stack.ss_sp = w->stacks + i * STACK; w->f[i].c.uc_stack.ss_size = STACK; w->f[i].c.uc_link = nullptr;
                makecontext(&w->f[i].c, body, 0); setcontext(&w->f[i].c);
            }
            made = true;
            for (uint32_t i = 0; i < l->block; ++i) done += w->f[i].done;
            if (done != 0 && done != l->block) { __atomic_store_n(&l->err, 2, __ATOMIC_RELAXED); __atomic_store_n(&l->next, l->grid, __ATOMIC_RELAXED); }
        }
    }
    free(w->stacks); free(w);
    return nullptr;
}
}  // namespace

void __syncthreads() { if (!_setjmp(w->f[w->now].at)) _longjmp(w->back, 1); }

extern "C" const uint8_t* tf_cpu_sizes(const char* n) { const Kernel* k = find(n); return k ? k->sizes : nullptr; }
extern "C" uint32_t tf_cpu_blocks() { return __atomic_load_n(&tf_ds_card_blocks, __ATOMIC_ACQUIRE); }
extern "C" int tf_cpu_launch(const char* n, uint32_t grid, uint32_t block, void* const* args) {
    const Kernel* k = find(n);
    if (!k || block > MAX) return 1;
    Launch l{k, args, grid, block, 0, 0};
    pthread_t t[4];
    int made = 0;
    while (made < 4 && !pthread_create(&t[made], nullptr, work, &l)) ++made;
    if (made < 4) __atomic_store_n(&l.next, grid, __ATOMIC_RELAXED);
    for (int i = 0; i < made; ++i) pthread_join(t[i], nullptr);
    return made < 4 ? 3 : l.err;
}
