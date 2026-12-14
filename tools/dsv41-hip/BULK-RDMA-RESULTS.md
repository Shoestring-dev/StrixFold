# Bulk RDMA results — 2026-12-04

## Decision

The implementation removes TCP collective payloads above the 4.25 MiB proxy-slot limit when explicitly selected. Both pinned-host RDMA and GPU DMA-BUF modes work on the actual ConnectX-4/gfx1151 pair. GPU DMA-BUF also removes bulk D2H/H2D staging. **The first model gain was about1.6%; the final CPU health-path refinement measures about3.8% at32K and2.8% at65K, still below the5% selection threshold. Keep the default legacy route. The2,000 uncached-token/s target remains unmet.**

Production continues to use original deployment19e0e7d66b38 and its original configuration. No storage, model, Engram table, production cache, network, kernel or firmware changes were made. All experiments use immutable private bundles and guarded windows with an independent watchdog,15-minute work limit and5-minute recovery reserve.

## Matched model measurement

Same v2 binaries on both hosts (`f0893ba0a9bbc622e52250f6eeab26dbd7531784`), changing only `TF_COLL_BULK`. Full1M pool/8streams, vision, original Engram, quantization and DSpark remain enabled. Deterministic numeric inputs, three runs per size/mode,64 output tokens, prompt caching disabled and cached_tokens=0. OS filesystem caches were allowed to warm; these are engine-cold measurements, not guaranteed cold-storage reads.

| Mode |32K prefill t/s (median; min–max)|32K TTFT|65K prefill t/s (median; min–max)|65K TTFT|
|---|---:|---:|---:|---:|
|Legacy TCP bulk|1829.65;1828.66–1833.26|17.913s|1801.86;1799.39–1802.26|36.378s|
|Staged RDMA|1835.41;1829.47–1838.00|17.859s|1809.76;1809.59–1814.53|36.220s|
|GPU DMA-BUF RDMA|1859.06;1857.33–1885.79|17.630s|1831.81;1831.40–1833.13|35.784s|

Engine gains versus legacy: staged+0.315%/+0.439%, direct+1.607%/+1.663% at32K/65K. Per-request decode median changes stay between-0.31% and+0.10% for these64-token samples. They do not establish aggregate eight-stream decode throughput. The fixed order and small sample count limit causal confidence for such small gains; no promotion is justified.

All18 timed requests produced identical64-token arrays. All21 final-position, full-vocabulary FP32 hashes matched reference (18requests+3startup probes). Minimum available system memory across these request intervals: Andromeda13.488GiB, Vivian12.384GiB. Sampled request deltas show zero RoCE retransmissions, packet-sequence errors, remote-access errors and port receive errors.

Raw requests, timing summaries, CSV and both-host samples: `results/bulk-20261204T193622Z-engine-*`, `profiles/bulk-20261204T193622Z-engine-*`. `bulk-repeat-v2-logit-equality.json` contains the exact numerical checks. `analyze_bulk_research.py` reproduces summaries and explicitly labels nearest-one-second counter boundaries.

The earlier one-run direct trial was slower (32K24.535sTTFT;65K45.545s). During its32K interval, Andromeda physically read approximately1.03GB in the engine process and averaged66% GPU busy. Repeated direct requests had effectively zero physical reads and were much faster. Do not attribute that first-run difference solely to transport. No production or OS cache was purged.

## Isolated exact-transport measurements

Nineteen settings: one legacy reference plus2/4/8MiB chunks×2/4/8 outstanding writes for each RDMA mode. Each setting checks nine sizes from1byte through200MiB, two validation calls per size, then3warm+20measured calls. Both ranks compare received buffers word-for-word. All342 validation calls/rank and3933 warm/measured calls/rank passed.

For out-of-place40MiB gathers, the conservative maximum of the two rank medians is:

|Path|Complete-operation time|Setting|
|---|---:|---|
|TCP|14.806ms|existing4MiB pipeline|
|Staged RDMA|16.252ms|2MiB,8outstanding (best sampled)|
|Direct RDMA|16.748ms|2MiB,4outstanding (best sampled)|

The30-repeat in-place check at the default4MiB/window4, matching the model's common alias layout, reports40MiB14.634ms TCP,16.358ms staged RDMA and16.382ms direct RDMA. Direct eliminates its own D2D copy in this layout. These isolated latency numbers are not model t/s. CPU resource totals include pattern generation and verification, so they are not pure polling overhead.

Both paths use the same direct Mellanox link. RDMA is functioning; it is not automatically faster than the existing pipelined TCP implementation. Gen3×4 limits remain, and the Ethernet100Gb/s advertisement is not a usable PCIe bandwidth promise. The isolated results and small engine gain argue against TCP-stack removal being the main remaining bottleneck.

Raw sweep: `bulk-20261204T192720Z-collective-*`; machine summary contains per-rank median/p95/p99/max/mean and process CPU/RSS. In-place raw data: `bulk-20261204T193622Z-engine-*-isolated-rank*.log`. One earlier launch failed before entering the benchmark, consistent with GPU-lock release timing; the bounded lock wait fixed the retry. Failed receipt192320 is preserved.

## GPU memory visibility and transport design

The independent HIP probe passed56cases/rank: staged/direct×four offsets×seven sizes64bytes–80MiB, each2warm+10measured iterations. GPU kernels produce TX data, prime old RX cache contents, and verify the entire received payload plus untouched redzones after NIC writes. System-release events are queried asynchronously. No payload/cache/redzone errors occurred. This probe uses its own single-write QP; exact new chunk-protocol correctness is established separately by real-HCA tests, the collective harness and model numerical checks.

The engine uses a separate bulk RC QP. SEND READY records validate epoch, full sequence, site, sizes, geometry and rank, and release receive ownership. Signaled WRITE WITH IMMEDIATE chunks have distinct offsets; up to8writes can be posted in a linked list. Default4MiB/window4 remains. Large messages adapt chunk size to at most64chunks rather than reduce context capacity. Existing small-message RDMA stays unchanged. Selected experimental modes fail on errors instead of silently falling back to TCP.

Pinned-host buffers and registrations are reused across gathers. Direct mode exports dedicated HIP communication allocations through HSA and registers them with `ibv_reg_dmabuf_mr`; unrelated arena, KV and model allocations are not exported. A system-release event precedes READY and NIC completion precedes fresh GPU consumer launches. This is validated for the current stack and is not a claim of support for persistent GPU polling kernels or arbitrary HIP allocations.

In the four-size model gate, each rank moved104,893,512,192bulk bytes across2554gathers. Staged mode reports209,787,024,384staging-copy bytes and6registrations; direct reports0bulk staging-copy bytes and8registrations. Both report zero TCP fallback submissions. Other GPU copies and existing API/bootstrap/control TCP still exist.

## Final source and validation

The final CPU runtime is v3 `e82334367aad100ec2df7cf0f2493d8fdc6fdd0d`. It adds sticky first-error propagation and drains staged DMA before model allocation teardown/error unwinding. The matched throughput table above measures v2; it is not a repeated v3 acceptance benchmark. Native v3 passed147/147build steps and531/531tests, real HCA included, and an exact legacy32K smoke. Inference kernels remain byte-identical under manifest `f26f9a71af0cadf6881fc7c1e1a02440acbd3e4b0ada9bd9a5086391b4e75b09`.

V3 passed all60API cases (20per mode), all15two-node peer-failure cases (5per mode), mixed decode equality, C8 token equality, both vision cases and all nine repeated/cross-reference boundary cases in every mode. Mixed decode maximum event gaps were1.5288s legacy,1.5323s staged and1.5298s direct; solo decode approximately61.3/61.7/61.4t/s respectively.

Direct v3 numerical validation at131072 and262144uncached tokens matched the known full final-vocabulary hashes exactly. Throughput was1756.86 and1393.01t/s, TTFT74.618 and188.210s. These were not matched long-context transport speedup experiments. Raw prefixes: bulk-20261204T195504Z-qual and bulk-20261204T200813Z-qual; numerical proof: bulk-v3-long-logit-equality.json.

### Final v4 CPU health-path refinement

The isolated process used substantial kernel CPU time even with RDMA data, because every progress iteration peeked an inherited TCP data socket configured with50us SO_BUSY_POLL. V4 limits liveness checks to100us intervals and explicitly disables busy polling on that health-only socket. CQ polling and atomic abort checks remain immediate. API/request-control TCP, global network settings and legacy mode are unchanged.

Final runtime v4 is2c39acbb1189cbf009be54587493f69484dbf782. It passed147/147build steps,532/532tests, both modes full nine-size collective validation,10additional peer-failure cases and exact legacy32K smoke. Inference kernels retain the same manifest. V4 raw prefix: research-20261204T202144Z-build.

Matched isolated4MiB/window4,20repetition out-of-place check on rank0:

|Mode|Kernel CPU seconds before→after|40MiB complete-operation median before→after|
|---|---:|---:|
|Staged RDMA|3.48→0.44|16.338→16.103ms|
|Direct RDMA|3.59→0.14|16.803→16.250ms|

Direct kernel CPU time fell96.1%; the busy loop moved mostly to user mode, so this is **not** a96% reduction in total CPU use. Total direct process CPU changed4.41→4.29s and wall4.40→4.28s. These totals include allocation, pattern generation and validation, and the samples are single processes per version. Per-rank raw data includes health-check counts (~34K rather than one health syscall per CQ iteration).

Final v4 measured three runs each in reverse order (direct first, legacy second), using the same binaries and cached_tokens=0:

|Mode|32K t/s median (min–max)|32K TTFT median|65K t/s median (min–max)|65K TTFT median|
|---|---:|---:|---:|---:|
|Legacy TCP bulk|1802.86 (1796.77–1806.53)|18.179s|1791.54 (1786.62–1791.68)|36.588s|
|Direct RDMA, refined health checks|1870.63 (1867.60–1877.13)|17.521s|1841.97 (1825.44–1846.16)|35.587s|

Observed engine gains are +3.759% and +2.815%. Decode medians change +5.50% and -0.18%; short 64-token samples have noticeable variability, so do not infer a general decode improvement. All 12 timed 64-token arrays match. All 23 full final-vocabulary hashes match across timed requests, cache phases and startup probes. Minimum available memory during timed intervals is 13.396 GiB on Andromeda and 12.493 GiB on Vivian. Selected steady request counter deltas again show zero retransmissions, packet-sequence errors, remote-access errors and port receive errors.

No mode meets the 5% selection or 2K t/s target. Keep legacy default. These fixed-order, small-sample results remain workload/cache/clock dependent. Raw data and sampled counters: `bulk-cache-20261204T202656Z-*`; separate performance summary: `-performance-summary.json`, CSV: `-requests.csv`. Numerical proof: `bulk-v4-full-logit-equality.json`.

### Cache compatibility and recovery

In a new private cache directory, cache-disabled references processed 8192/12288/16384 tokens with zero hits. Staged mode then extended prompts with 4096/8192 cached tokens. After stopping that process, direct mode resumed 16384 tokens from disk with 12288 cached and 4096 uncached. Every 64-token array and final full-vocabulary hash matched its cold reference. RAM/disk hits are not separately observable in the prefix phase; the fresh-process resume is the persistence proof. Original production caches were untouched. Existing deploy-ID namespace separation remains; this proves cross-mode compatibility within v4, not automatic reuse of original 19e cache namespaces.

The generated cache-summary filename initially collided with the performance analyzer output. The analyzer now writes a separate performance summary; the cache summary was regenerated with an explicit reconstruction marker from intact raw phase records and successful controller receipts. No raw result or cache data was lost.

Production was restored after every window. Final strong audit `final-state-20261204T203733Z.json` passes all checks, including original config/current links/source patches, both resident ranks/locks, full context/eight streams and no private listener. Both-host kernel journal scan `kernel-journal-check-20261204T203708Z.json` reports no matching GPU fault/reset/aperture/OOM/RDMA kernel failures. Source formatting and Python checks pass. No production deployment is selected.

## Why2K is still unmet

Prior both-rank profiling on these same inference kernels showed32K kernel/copy activity17.18s of18.21s, and a broad93K prompt with approximately49s of GPU idle overlapping the remote Engram join. See `NEXT-PLAN-RESULTS.md` and `BOTTLENECKS.md`. Those are observations from instrumented traces, not universal hardware ceilings; overlapping intervals must not be added. Removing a mostly overlapped communication path cannot erase the compute or storage critical path. This implementation neither modifies EXL3 kernels nor replaces the deferred storage path.

No expensive near-million-token benchmark is justified by a sub5% short-context result. The full configured capacity and feature set remain, and additional long tests here serve numerical/stability validation, not a claim of general2Kt/s performance.
