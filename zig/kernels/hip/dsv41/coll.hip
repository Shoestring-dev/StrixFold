/* w-link's collectives proxy kernels (tools/dsv41-hip/COLLECTIVES-DESIGN.md section 2.5): the GPU half of tcp_proxy,
 * the all-gather that can live inside a HIP graph. Per gather, on the model stream:
 *   stage   copies this rank's block into its transmit slot of a mapped coherent slab and into its own place in recv,
 *           then publishes the slot (`ready = seq`) for the host proxy thread, which sends it over TCP and receives
 *           the peer's block into the slot's receive half (`done = seq`);
 *   collect waits for `done == seq` (one guard load per block, never per thread), copies the peer's block into recv,
 *           and releases the slot (`consumed = seq`).
 * The sequence number lives in the slab and is advanced by the stage kernel itself, so a replayed graph runs fresh
 * gathers; the size and site of each gather are written into its slot for the proxy, which never sees the host call.
 * Every wait is bounded (wall_clock64 ticks): on timeout or a set abort word the kernel sets abort and returns without
 * touching the data, and the host proxy fails the collective. Ordering: the copies end with __threadfence_system and
 * the flags are system-scope release stores / acquire loads on fine-grained (coherent) host memory, as the gpuvis
 * Phase-0 test validated on gfx1151 (0 element errors over 161,930 exchanges per rank, slots reused >= 1,275 times). */
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
#include "abi.h"

// the slab header: tf_ds_coll_shared / tf_ds_coll_slot, one definition in abi.h (checked against tcp_proxy.zig)

__device__ __forceinline__ bool tf_ds_coll_aborted(tf_ds_coll_shared* s) {
    return __hip_atomic_load(&s->abort, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0;
}

// 2 only over 0: the host's 1 (its poison, close) stays, so the proxy's log tells a device wait that gave up from the
// host's abort (tcp_proxy.zig deviceGaveUp)
__device__ __forceinline__ void tf_ds_coll_fail(tf_ds_coll_shared* s) {
    uint32_t idle = 0u;
    __hip_atomic_compare_exchange_strong(&s->abort, &idle, 2u, __ATOMIC_RELEASE, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Copies `bytes` (any size; 16-byte words where both ends allow it) with the whole grid.
__device__ __forceinline__ void tf_ds_coll_copy(uint8_t* dst, const uint8_t* src, uint64_t bytes) {
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    if ((((uintptr_t)dst | (uintptr_t)src) & 15) == 0) {
        const uint64_t n16 = bytes / 16;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (uint64_t i = tid; i < n16; i += step) d4[i] = s4[i];
        for (uint64_t i = n16 * 16 + tid; i < bytes; i += step) dst[i] = src[i];
    } else {
        for (uint64_t i = tid; i < bytes; i += step) dst[i] = src[i];
    }
}

// A stream-ordered completion marker, following the existing system-release producer event.
// No payload copy: NIC reads remain from the registered GPU allocation.
extern "C" __global__ void __launch_bounds__(32) tf_ds_coll_bulk_signal(uint64_t* ready, uint64_t sequence) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(ready, sequence, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

/* stage: tx = slab transmit slots (nslot x slot_bytes), own = recv + rank * bytes (skipped when equal to send). */
extern "C" __global__ void __launch_bounds__(256) tf_ds_coll_stage(tf_ds_coll_shared* s, const uint8_t* send,
        uint8_t* tx, uint8_t* own, uint64_t bytes, uint64_t slot_bytes, uint32_t nslot, uint32_t site,
        uint64_t deadline_ticks) {
    __shared__ uint64_t q_s;
    __shared__ int go;
    if (threadIdx.x == 0) {
        go = 0;
        const uint64_t q = __hip_atomic_load(&s->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) + 1;
        q_s = q;
        const uint32_t slot = (uint32_t)(q % nslot);
        // the slot is free once the gather nslot earlier through it was collected
        const uint64_t start = wall_clock64();
        while (!tf_ds_coll_aborted(s)) {
            const uint64_t c = __hip_atomic_load(&s->slot[slot].consumed, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (q <= nslot || c + nslot >= q) { go = 1; break; }
            if (wall_clock64() - start >= deadline_ticks) { tf_ds_coll_fail(s); break; }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    if (!go) return;
    const uint64_t q = q_s;
    const uint32_t slot = (uint32_t)(q % nslot);
    tf_ds_coll_copy(tx + (uint64_t)slot * slot_bytes, send, bytes);
    if (own != send) tf_ds_coll_copy(own, send, bytes);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t n = __hip_atomic_fetch_add(&s->staged, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1;
        if (n == gridDim.x) {
            __hip_atomic_store(&s->staged, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s->slot[slot].bytes = bytes;
            s->slot[slot].site = site;
            __hip_atomic_store(&s->seq, q, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&s->slot[slot].ready, q, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

/* collect: rx = slab receive slots (nslot x slot_bytes), peer = recv + peer_rank * bytes. */
__device__ __forceinline__ bool tf_ds_coll_wait_done(tf_ds_coll_shared* s, uint32_t nslot, uint64_t deadline_ticks,
        uint64_t& q_out) {
    __shared__ int go;
    __shared__ uint64_t q_s;
    if (threadIdx.x == 0) {
        go = 0;
        const uint64_t q = __hip_atomic_load(&s->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        q_s = q;
        const uint32_t slot = (uint32_t)(q % nslot);
        const uint64_t start = wall_clock64();
        while (!tf_ds_coll_aborted(s)) {
            const uint64_t d = __hip_atomic_load(&s->slot[slot].done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (d == q) { go = 1; break; }
            if (d > q || wall_clock64() - start >= deadline_ticks) { tf_ds_coll_fail(s); break; }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    q_out = q_s;
    return go != 0;
}

__device__ __forceinline__ void tf_ds_coll_release(tf_ds_coll_shared* s, uint64_t q, uint32_t nslot) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t n = __hip_atomic_fetch_add(&s->collected, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1;
        if (n == gridDim.x) {
            __hip_atomic_store(&s->collected, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&s->slot[(uint32_t)(q % nslot)].consumed, q, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_ds_coll_collect(tf_ds_coll_shared* s, const uint8_t* rx,
        uint8_t* peer, uint64_t bytes, uint64_t slot_bytes, uint32_t nslot, uint64_t deadline_ticks) {
    uint64_t q = 0;
    if (!tf_ds_coll_wait_done(s, nslot, deadline_ticks, q)) return;
    const uint32_t slot = (uint32_t)(q % nslot);
    tf_ds_coll_copy(peer, rx + (uint64_t)slot * slot_bytes, bytes);
    tf_ds_coll_release(s, q, nslot);
}

/* Fused collect + glue.add2_bf16 (COLL_FOLD for Engram gathers): reads peer directly from the RX slot, adds in
 * exact rank order (rank 0 + rank 1), rounds to nearest-even bf16 into `out`, and releases the slot. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_coll_collect_add2_bf16(tf_ds_coll_shared* s,
        const uint8_t* rx, const float* own, __hip_bfloat16* out, uint64_t count, uint64_t slot_bytes,
        uint32_t nslot, uint32_t rank, uint64_t deadline_ticks) {
    uint64_t q = 0;
    if (!tf_ds_coll_wait_done(s, nslot, deadline_ticks, q)) return;
    const uint32_t slot = (uint32_t)(q % nslot);
    const float* peer = reinterpret_cast<const float*>(rx + (uint64_t)slot * slot_bytes);
    const float* g0 = (rank == 0) ? own : peer;
    const float* g1 = (rank == 0) ? peer : own;
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    if (((((uintptr_t)g0 | (uintptr_t)g1) & 15) == 0) && ((((uintptr_t)out) & 7) == 0)) {
        const uint64_t n4 = count >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(g0);
        const float4* b4 = reinterpret_cast<const float4*>(g1);
        uint2* o4 = reinterpret_cast<uint2*>(out);
        for (uint64_t i = tid; i < n4; i += step) {
            const float4 a = a4[i], b = b4[i];
            const uint32_t h0 = __bfloat16_as_ushort(__float2bfloat16(a.x + b.x));
            const uint32_t h1 = __bfloat16_as_ushort(__float2bfloat16(a.y + b.y));
            const uint32_t h2 = __bfloat16_as_ushort(__float2bfloat16(a.z + b.z));
            const uint32_t h3 = __bfloat16_as_ushort(__float2bfloat16(a.w + b.w));
            o4[i] = make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));
        }
        for (uint64_t i = (n4 << 2) + tid; i < count; i += step) out[i] = __float2bfloat16(g0[i] + g1[i]);
    } else {
        for (uint64_t i = tid; i < count; i += step) out[i] = __float2bfloat16(g0[i] + g1[i]);
    }
    tf_ds_coll_release(s, q, nslot);
}

/* Fused collect + _hc_post / _hc_post_only (COLL_FOLD): reads peer directly from the RX slot, sums g0 + g1 in exact
 * rank order -> bf16, contracts all 4 streams in exact _hc_post_only fmaf order (safe for h_out == h_in in place),
 * writes h_out, and releases the slot. Requires d % 4 == 0 and 16-byte aligned g0/g1, 8-byte aligned h_in/h_out. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_coll_collect_hc_post(tf_ds_coll_shared* s,
        const uint8_t* rx, const float* own, const uint16_t* h_in, uint16_t* h_out, const float* post,
        const float* comb, uint32_t rows, uint32_t d, uint64_t slot_bytes, uint32_t nslot, uint32_t rank,
        uint64_t deadline_ticks) {
    uint64_t q = 0;
    if (!tf_ds_coll_wait_done(s, nslot, deadline_ticks, q)) return;
    const uint32_t slot = (uint32_t)(q % nslot);
    const float* peer = reinterpret_cast<const float*>(rx + (uint64_t)slot * slot_bytes);
    const float* g0 = (rank == 0) ? own : peer;
    const float* g1 = (rank == 0) ? peer : own;
    const uint32_t d4 = d >> 2;
    const uint64_t total4 = (uint64_t)rows * d4;
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    const float4* g0_4 = reinterpret_cast<const float4*>(g0);
    const float4* g1_4 = reinterpret_cast<const float4*>(g1);
    for (uint64_t idx = tid; idx < total4; idx += step) {
        const uint32_t r = (uint32_t)(idx / d4);
        const uint32_t col = (uint32_t)(idx % d4) << 2;
        const float4 a = g0_4[idx], b = g1_4[idx];
        const float yb[4] = {
            __bfloat162float(__float2bfloat16(a.x + b.x)),
            __bfloat162float(__float2bfloat16(a.y + b.y)),
            __bfloat162float(__float2bfloat16(a.z + b.z)),
            __bfloat162float(__float2bfloat16(a.w + b.w)),
        };
        const uint64_t hbase = (uint64_t)r * 4u * d + col;
        float xv[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 u = *reinterpret_cast<const uint2*>(h_in + hbase + (uint64_t)j * d);
            xv[j][0] = __uint_as_float(u.x << 16);
            xv[j][1] = __uint_as_float(u.x & 0xFFFF0000u);
            xv[j][2] = __uint_as_float(u.y << 16);
            xv[j][3] = __uint_as_float(u.y & 0xFFFF0000u);
        }
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const float c0 = comb[(uint64_t)r * 16 + 0 * 4 + st];
            const float c1 = comb[(uint64_t)r * 16 + 1 * 4 + st];
            const float c2 = comb[(uint64_t)r * 16 + 2 * 4 + st];
            const float c3 = comb[(uint64_t)r * 16 + 3 * 4 + st];
            const float ps = post[(uint64_t)r * 4 + st];
            uint32_t ob[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float v = fmaf(ps, yb[e], fmaf(c3, xv[3][e], fmaf(c2, xv[2][e], fmaf(c0, xv[0][e], c1 * xv[1][e]))));
                ob[e] = __bfloat16_as_ushort(__float2bfloat16(v));
            }
            *reinterpret_cast<uint2*>(h_out + hbase + (uint64_t)st * d) = make_uint2(ob[0] | (ob[1] << 16), ob[2] | (ob[3] << 16));
        }
    }
    tf_ds_coll_release(s, q, nslot);
}

/* Fused collect + 2x copyRows transpose for R > 1 head logits (COLL_FOLD): writes rank 0's and rank 1's rows
 * directly into row-interleaved [rows, 2, row_bytes] `out` in one pass, skipping rd.hg[peer] and both copyRows. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_coll_collect_head_rows(tf_ds_coll_shared* s,
        const uint8_t* rx, const uint8_t* own, uint8_t* out, uint64_t row_bytes, uint64_t slot_bytes,
        uint32_t rows, uint32_t nslot, uint64_t deadline_ticks, uint32_t rank) {
    uint64_t q = 0;
    if (!tf_ds_coll_wait_done(s, nslot, deadline_ticks, q)) return;
    const uint32_t slot = (uint32_t)(q % nslot);
    const uint8_t* peer = rx + (uint64_t)slot * slot_bytes;
    const uint8_t* g0 = (rank == 0) ? own : peer;
    const uint8_t* g1 = (rank == 0) ? peer : own;
    const uint64_t n16 = row_bytes >> 4;
    const uint64_t total = (uint64_t)rows * n16;
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    const uint4* s0 = reinterpret_cast<const uint4*>(g0);
    const uint4* s1 = reinterpret_cast<const uint4*>(g1);
    uint4* dst = reinterpret_cast<uint4*>(out);
    for (uint64_t idx = tid; idx < total; idx += step) {
        const uint64_t r = idx / n16;
        const uint64_t j = idx % n16;
        const uint64_t base = r * (2 * n16);
        dst[base + j] = s0[idx];
        dst[base + n16 + j] = s1[idx];
    }
    tf_ds_coll_release(s, q, nslot);
}

/* stage_f32_bf16 (COLL_DTYPE=bf16): rounds `count` fp32 values from `send` to bf16 into the TX slot (halving wire
 * bytes to count * 2) and writes exact bf16-rounded fp32 into `own` (safe for own == send in place) so both ranks
 * accumulate bit-identical f32(bf16(g0)) and f32(bf16(g1)). Matches params.Stage layout (count in bytes slot). */
extern "C" __global__ void __launch_bounds__(256) tf_ds_coll_stage_f32_bf16(tf_ds_coll_shared* s, const float* send,
        uint8_t* tx, float* own, uint64_t count, uint64_t slot_bytes, uint32_t nslot, uint32_t site,
        uint64_t deadline_ticks) {
    __shared__ uint64_t q_s;
    __shared__ int go;
    if (threadIdx.x == 0) {
        go = 0;
        const uint64_t q = __hip_atomic_load(&s->seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) + 1;
        q_s = q;
        const uint32_t slot = (uint32_t)(q % nslot);
        const uint64_t start = wall_clock64();
        while (!tf_ds_coll_aborted(s)) {
            const uint64_t c = __hip_atomic_load(&s->slot[slot].consumed, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (q <= nslot || c + nslot >= q) { go = 1; break; }
            if (wall_clock64() - start >= deadline_ticks) { tf_ds_coll_fail(s); break; }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    if (!go) return;
    const uint64_t q = q_s;
    const uint32_t slot = (uint32_t)(q % nslot);
    uint16_t* dst = reinterpret_cast<uint16_t*>(tx + (uint64_t)slot * slot_bytes);
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    if (((((uintptr_t)send | (uintptr_t)own) & 15) == 0) && (((uintptr_t)dst & 7) == 0)) {
        const uint64_t n4 = count >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(send);
        float4* o4 = reinterpret_cast<float4*>(own);
        uint2* t4 = reinterpret_cast<uint2*>(dst);
        for (uint64_t i = tid; i < n4; i += step) {
            const float4 a = s4[i];
            const uint32_t h0 = __bfloat16_as_ushort(__float2bfloat16(a.x));
            const uint32_t h1 = __bfloat16_as_ushort(__float2bfloat16(a.y));
            const uint32_t h2 = __bfloat16_as_ushort(__float2bfloat16(a.z));
            const uint32_t h3 = __bfloat16_as_ushort(__float2bfloat16(a.w));
            t4[i] = make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));
            o4[i] = make_float4(__uint_as_float(h0 << 16), __uint_as_float(h1 << 16),
                                __uint_as_float(h2 << 16), __uint_as_float(h3 << 16));
        }
        for (uint64_t i = (n4 << 2) + tid; i < count; i += step) {
            const uint32_t h = __bfloat16_as_ushort(__float2bfloat16(send[i]));
            dst[i] = (uint16_t)h;
            own[i] = __uint_as_float(h << 16);
        }
    } else {
        for (uint64_t i = tid; i < count; i += step) {
            const uint32_t h = __bfloat16_as_ushort(__float2bfloat16(send[i]));
            dst[i] = (uint16_t)h;
            own[i] = __uint_as_float(h << 16);
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t n = __hip_atomic_fetch_add(&s->staged, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1;
        if (n == gridDim.x) {
            __hip_atomic_store(&s->staged, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s->slot[slot].bytes = count * 2;
            s->slot[slot].site = site;
            __hip_atomic_store(&s->seq, q, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&s->slot[slot].ready, q, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

/* collect_bf16_f32 (COLL_DTYPE=bf16): waits for done == q, widens `count` bf16 values from the RX slot directly to
 * fp32 into `peer`, and releases the slot. Matches params.Collect layout (count in bytes slot). */
extern "C" __global__ void __launch_bounds__(256) tf_ds_coll_collect_bf16_f32(tf_ds_coll_shared* s, const uint8_t* rx,
        float* peer, uint64_t count, uint64_t slot_bytes, uint32_t nslot, uint64_t deadline_ticks) {
    uint64_t q = 0;
    if (!tf_ds_coll_wait_done(s, nslot, deadline_ticks, q)) return;
    const uint32_t slot = (uint32_t)(q % nslot);
    const uint16_t* src = reinterpret_cast<const uint16_t*>(rx + (uint64_t)slot * slot_bytes);
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    if ((((uintptr_t)src & 7) == 0) && (((uintptr_t)peer & 15) == 0)) {
        const uint64_t n4 = count >> 2;
        const uint2* s4 = reinterpret_cast<const uint2*>(src);
        float4* p4 = reinterpret_cast<float4*>(peer);
        for (uint64_t i = tid; i < n4; i += step) {
            const uint2 u = s4[i];
            p4[i] = make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
                                __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
        }
        for (uint64_t i = (n4 << 2) + tid; i < count; i += step)
            peer[i] = __uint_as_float((uint32_t)src[i] << 16);
    } else {
        for (uint64_t i = tid; i < count; i += step)
            peer[i] = __uint_as_float((uint32_t)src[i] << 16);
    }
    tf_ds_coll_release(s, q, nslot);
}

/* Fused collect_bf16 + _hc_post (COLL_DTYPE=bf16 + COLL_FOLD): reads peer bf16 directly from the RX slot, adds own
 * (already rounded to f32(bf16) by stage_f32_bf16) + f32(peer) in rank order -> bf16, contracts all 4 streams into
 * h_out (safe for h_out == h_in), and releases the slot. Matches params.CollectHcPost layout. */
extern "C" __global__ void __launch_bounds__(256) tf_ds_coll_collect_bf16_hc_post(tf_ds_coll_shared* s,
        const uint8_t* rx, const float* own, const uint16_t* h_in, uint16_t* h_out, const float* post,
        const float* comb, uint32_t rows, uint32_t d, uint64_t slot_bytes, uint32_t nslot, uint32_t rank,
        uint64_t deadline_ticks) {
    uint64_t q = 0;
    if (!tf_ds_coll_wait_done(s, nslot, deadline_ticks, q)) return;
    const uint32_t slot = (uint32_t)(q % nslot);
    const uint2* peer4 = reinterpret_cast<const uint2*>(rx + (uint64_t)slot * slot_bytes);
    const float4* own4 = reinterpret_cast<const float4*>(own);
    const uint32_t d4 = d >> 2;
    const uint64_t total4 = (uint64_t)rows * d4;
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t idx = tid; idx < total4; idx += step) {
        const uint32_t r = (uint32_t)(idx / d4);
        const uint32_t col = (uint32_t)(idx % d4) << 2;
        const float4 ov = own4[idx];
        const uint2 pu = peer4[idx];
        const float4 pv = make_float4(__uint_as_float(pu.x << 16), __uint_as_float(pu.x & 0xFFFF0000u),
                                      __uint_as_float(pu.y << 16), __uint_as_float(pu.y & 0xFFFF0000u));
        const float4 a = (rank == 0) ? ov : pv;
        const float4 b = (rank == 0) ? pv : ov;
        const float yb[4] = {
            __bfloat162float(__float2bfloat16(a.x + b.x)),
            __bfloat162float(__float2bfloat16(a.y + b.y)),
            __bfloat162float(__float2bfloat16(a.z + b.z)),
            __bfloat162float(__float2bfloat16(a.w + b.w)),
        };
        const uint64_t hbase = (uint64_t)r * 4u * d + col;
        float xv[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 u = *reinterpret_cast<const uint2*>(h_in + hbase + (uint64_t)j * d);
            xv[j][0] = __uint_as_float(u.x << 16);
            xv[j][1] = __uint_as_float(u.x & 0xFFFF0000u);
            xv[j][2] = __uint_as_float(u.y << 16);
            xv[j][3] = __uint_as_float(u.y & 0xFFFF0000u);
        }
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const float c0 = comb[(uint64_t)r * 16 + 0 * 4 + st];
            const float c1 = comb[(uint64_t)r * 16 + 1 * 4 + st];
            const float c2 = comb[(uint64_t)r * 16 + 2 * 4 + st];
            const float c3 = comb[(uint64_t)r * 16 + 3 * 4 + st];
            const float ps = post[(uint64_t)r * 4 + st];
            uint32_t ob[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float v = fmaf(ps, yb[e], fmaf(c3, xv[3][e], fmaf(c2, xv[2][e], fmaf(c0, xv[0][e], c1 * xv[1][e]))));
                ob[e] = __bfloat16_as_ushort(__float2bfloat16(v));
            }
            *reinterpret_cast<uint2*>(h_out + hbase + (uint64_t)st * d) = make_uint2(ob[0] | (ob[1] << 16), ob[2] | (ob[3] << 16));
        }
    }
    tf_ds_coll_release(s, q, nslot);
}
