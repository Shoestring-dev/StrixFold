# RDMA tuning and overlap continuation

To select this optional path, follow [enablement and rollback](RDMA-ENABLEMENT.md).

This phase implemented and measured optional direct-memory RDMA progress and ZIP overlap. The balanced comparison improves uncached prefill by about 2%, below the 5% selection gate and the 2,000 uncached tokens/s target. Production keeps its original deployment and the transport default remains `legacy`. Final-runtime qualification, one-ticket controls, private cache restart and bounded recovery audits passed. No production activation was selected.

## Changes

The original direct DMA-BUF bulk transport now has an optional persistent CPU 7 worker, two independently owned ZIP gather tickets, full-generation protocol 2 validation, one global outstanding-write window, oldest-first or round-robin posting, selective signaling 1/4/8, monotonic background first-error propagation, and optional bounded HIP producer-event query cadence. Existing ZIP A/B communication buffers are reused, with same-stream/cross-disjoint ownership checks; there is no extra landing copy. The small-message proxy stays on CPU 6. No serving GPU arithmetic, quantization, Engram policy, context capacity, original cache or API metadata changed.

Defaults: `legacy`, inline progress, one inflight gather, signaling every completion, 4 MiB chunks, window 4, `round_robin`, and producer polling interval 0. Worker/two-ticket/pacing are direct DMA-BUF opt-ins and require matching settings on both ranks. Incompatible options fail before serving. System-release producer events and NIC completion before fresh GPU consumers remain mandatory. See RDMA-OVERLAP-IMPLEMENTATION.md for source functions, ownership, teardown and failure contracts.

## Balanced engine comparison

Same binary/runtime bcd249a, immutable rdma-overlap-oldest, identical model/input/kernel kit and settings except transport. Order AB then BA; one warmup per context/process excluded, six measured 64-output-token requests per context/mode. Both 32K/65K have cached_tokens=0 and every generated token/full final-position FP32 vocabulary hash agrees. Engine-cold excludes prompt-cache hits; OS filesystem caches were not purged. These compare against the same build's legacy transport, not the historical 603/805/1173 t/s deployments.

|Prompt tokens|Legacy engine t/s|Direct worker2 oldest engine t/s|Gain|Legacy client TTFT|Direct client TTFT|Saved|
|---:|---:|---:|---:|---:|---:|---:|
|32,768|1,823.64|1,860.98|2.05%|17.9731s|17.6120s|0.3611s|
|65,536|1,798.17|1,835.27|2.06%|36.4549s|35.7161s|0.7388s|

32K measured engine ranges:1819.57–1829.63 legacy,1853.87–1872.80 direct; sample standard deviations4.27/7.03 t/s.65K:1796.58–1799.69 legacy,1834.69–1836.16 direct; standard deviations1.11/.60. Decode median changes-.223%/-.254%, inside the-2% bound. Client TTFT is independently measured from request to first streamed token; it is not substituted for the engine's prefill timer.

Primary receipts: overlap-20261205T010914Z-ab and overlap-20261205T011958Z-ba. Machine summaries: results/overlap-oldest-abba-summary.json and overlap-oldest-resources.json. Later runtime revisions add background-error visibility and pacing options; this table is not a claim of a fresh balanced final-runtime acceptance run. A final-runtime same-build three-repeat spotcheck is separate below.

The 5% short gate fails at both contexts, as does 2,000 t/s. Reaching2,000 from these measured direct rates would still require 7.47%/8.98% higher throughput. No confirmation ABBA or broad 93K/131K/262K performance expansion is warranted by these results. The earlier phase's131K/262K direct numerical checks remain historical evidence, not new two-ticket long-context validation. No million-token run was repeated in this continuation.

## Sweeps and rejected tuning

Geometry:38 settings across separate/in-place layouts,14 sizes each,5 warmup+50 measured per rank. Staged/direct 2/4/8 MiB×window2/4/8 versus legacy. No direct setting reaches 1% weighted gain at measured 40/50 MiB model sizes (all within 0.12%); retain 4 MiB/window4. The original harness lacked12 MiB:4.55% of model bulk calls were explicitly excluded, with no interpolation. The subsequent harness adds exact12 MiB.

Progress/signaling: eight settings×two layouts×15 sizes×(5 warmup + 50 measured). All data checks passed. Signal 4/8 were-.14% to-.29% versus their corresponding signal1 weighted 12/40/50 MiB medians, worst sampled p99 increase1.37%, no CPU reduction. Keep 1. Percentiles use individual paired-rank complete-operation samples, not averages. Process CPU includes the whole microbenchmark, so is not pure CQ-polling CPU.

Round-robin two-ticket model AB improved 1.48%/1.63% at 32K/65K; not balanced ABBA. Its profile showed younger chunks posted before the older gather's last chunk79 times rank0/59 rank1 among 2114 bulk operations, motivating oldest-first. This is a scheduling observation, not proof all interval overlap was removable.

Sleep-only 25 µs producer pacing lowered observed process CPU about 25%/31% across hosts, but failed the≥1% both-context throughput gate. GPU clocks did not consistently improve. The final query-cadence candidate limits event queries during active gathers while continuing CQ progress immediately. Same-build 0 vs 25 µs comparison overlap-20261205T022522Z-ab (one excluded warmup+three measured/context/mode) changed 32K throughput 1872.66→1859.59 t/s (-.70%),65K1835.73→1842.71 (+.38%). It fails the≥1% gain at both sizes, so no reverse BA was run and polling remains 0. Process CPU medians fell 1.273→.915 cores Andromeda (28.1%) and 1.157→.764Vivian (34.0%); clocks2463.5→2454.5 MHz /2447→2441.5 did not improve. Across the eight requests per mode, rank0 event queries fell 789,301,864→5,906,340 and rank1 831,689,386→6,244,718 (over 99%). This is a CPU-efficiency option, not a selected throughput improvement. The full feature qualification uses retained poll0; poll25 has microbenchmark and numerical model validation, not a separate full feature qualification. Raw summary overlap-cadence-ab-summary.json and overlap-query-cadence-resources.json. No clock, IRQ, affinity policy outside private per-thread settings, power limit or system configuration was changed.

## Critical path and hardware interpretation

Both-rank ZIP-preserving traces match 6648 collective identities in the inline and worker2 profiles, without dropped records. Actual bulk shape per 32K is 640×40 MiB+32×12 MiB+32×50 MiB;65K doubles this. GPU kernel/copy unions and communication intervals overlap and must not be added.

|Diagnostic direct run|Context|Prefill|Rank0 GPU/copy union|Rank0 GPU idle|
|---|---:|---:|---:|---:|
|Inline|32,768|17.3965s|16.4513s|.9452s|
|Inline|65,536|35.8747s|33.5091s|2.3656s|
|Worker2 round robin|32,768|17.4903s|16.4037s|1.0866s|
|Worker2 round robin|65,536|35.6164s|33.4741s|2.1424s|

These are instrumented diagnostic runs, not acceptance benchmarks. Existing communication already overlaps substantial GPU execution. Typical begin-to-end-entry submission gap 116–167 us leaves little for a worker alone to hide. Worker2 local-READY overlap.8215/1.6422s occurs during GPU idle, but local READY does not prove both ranks' producers are ready; the finalized analyzer separately reports two simultaneously submitted gathers on both ranks: .7298/1.4729s in the round-robin profile after a31.1 µs clock-uncertainty margin, versus local-only .8215/1.6422s. The oldest profile has .6076/1.3164s both-rank overlap versus2.4576/1.7950s local-only overlap, showing why local READY alone can greatly overstate a communication opportunity. The oldest profile's32K storage-associated idle differs, so its wall time cannot be causally compared as scheduling-only evidence.

Isolated40 MiB direct complete-operation time~16.25 ms implies~41.3 Gbps aggregate payload, consistent with the measured~42 Gbps bidirectional link. TCP~14.79 ms in that microbenchmark is faster; both use the same Mellanox link. RDMA works, but bypassing TCP does not increase negotiated PCIe bandwidth or eliminate synchronization. At about 28.9 GB outgoing bulk/rank per 32K, an ideal~21 Gbps/rank share supports~3Kt/s of this payload alone; GPU work, contention and protocol dependencies remain. This is neither an achievable throughput promise nor an architectural impossibility bound. The measured small end-to-end gains and GPU-active unions point toward GPU kernels/memory and actual dependency stalls as the next useful profiling targets. Storage attribution remains separate/deferred.

## Resources and stability

Primary ABBA measured-request sampled minimum MemAvailable13.443 GiB Andromeda/12.515 GiB Vivian (including warmups:13.443/12.462 GiB); root device allocation rose 89,635,840 bytes (85.48 MiB), below 512 MiB/rank budget. UMA RSS, GTT and device bytes can overlap and are not summed. Sampled RDMA retransmission/error deltas were zero. Small host-wide swap activity was observed (339/24 pages across the measured request intervals, excluding warmups); do not claim zero swap.

GPU clock medians differed: legacy 2563/2553.5 MHz, worker2 2455/2433.5 MHz; reported package/GPU power was~120.3 W and peak temperatures102/101 C. These observations do not establish a power/thermal cause. Primary process CPU medians were similar (~1.26/1.15 cores). Raw 1s host-wide counters can include adjacent work; physical process reads are not uniquely attributed to Engram.

## Validation and bounded operation

Final runtime 6f2c542, immutable rdma-overlap-cadence:147 build steps/544 tests, actual staged/direct engine collectives,24 two-ticket GPU-produced/GPU-verified cases per rank, and 11 peer-failure cases including completed-A/unconsumed while background-B fails. First error stays visible through status, both finishes, future begin/allGather and abort. Serving kernel kit SHA256f26f9a71af0cadf6881fc7c1e1a02440acbd3e4b0ada9bd9a5086391b4e75b09 is byte-identical. No new lean-rule problems relative to db7fac5; bulk modules split below 600 lines.

Earlier runtime bcd249a and async-error-fixed b8f77f3 each passed 40 API cases (20 legacy+20 worker2), mixed decode, eight concurrent8192-token prefills, short concurrency, both vision cases, and all nine ZIP/prefix boundary cases. Newest-runtime 6f2c542 repeats also passed 40 API cases, mixed decode, C8 short/long, both vision cases and all nine boundaries in bulk-20261205T023556Z-qual. Same-build mixed max gap 1.52734s legacy/1.52572s direct2; solo decode62.061/62.174 t/s. Inline/worker1 controls and staged-prefix→fresh direct-worker2 disk resume also passed; final details follow.

All model/build tests use independently watched 20-minute windows (15 minutes work + 5 minutes recovery), ≥8 GiB MemAvailable/rank, and ≥60 seconds of original-production availability between windows. Builds run offline on Andromeda only; Vivian receives immutable artifacts. Engineering failures are retained: missing rank1-logits assumption, updated smoke-kernel-count fixture, test-only strict-kernel launch, and dirty-source preflight. Failed gates were fixed and repeated; no serving strict gate was relaxed. Hold markers stop outer chains after successful recovery for reviewed source changes. All final receipts are complete and original production is restored. Final audit details follow.

## Activation and rollback

The private cache test establishes cross-mode compatibility within the same final build; deploy-ID namespace separation does not imply automatic reuse of the original production cache namespace.

No experimental activation is selected. Original deployment19e0e7d66b38/configuration and local patches remain intact. Experimental controls are available only for further reviewed private use. Defaulting tolegacy/inline/inflight1/poll0 avoids the new protocol; changing both ranks' options requires restart. The independent recovery controller restores original binaries/configuration; no model, original cache, storage or system rollback is necessary.


## Final-runtime inline versus one-worker control

`research-20261205T024850Z-control` passed all 20 API checks, mixed decode, C8 short/long, both vision cases and all nine boundaries. It restored original production after 852.7 seconds (the exact receipt is authoritative). This fixed-order diagnostic uses three inline samples after one excluded warmup per size and all three worker1 samples, including its first request. It is not balanced acceptance evidence.

| Tokens | Inline engine t/s | Worker1 engine t/s | Inline client TTFT | Worker1 client TTFT |
|---:|---:|---:|---:|---:|
| 32,768 | 1,860.36 | 1,851.73 | 17.6177s | 17.7002s |
| 65,536 | 1,836.95 | 1,833.91 | 35.6834s | 35.7430s |

The worker alone shows no throughput gain (−0.46%/−0.17%). The first inline 32K request was 896.7 t/s and is retained in raw results as the predefined warmup; no cause is established. Excluding it does not establish first-request performance or an unpurged-storage cold guarantee. This phase's positive balanced result is the combined direct worker2 path versus legacy, not a demonstrated gain from adding a worker to direct inline.


## Final runtime spotcheck and persistent cache

Immutable `rdma-overlap-cadence`, runtime `6f2c542741dcece533ce66b08d412b7ed240436d`. Fixed direct→legacy order, three uncached measured requests per context/mode, no excluded warmup in this spotcheck. It is separate from the balanced primary comparison on the earlier runtime.

|Mode|Tokens|Engine median t/s|Engine min–max|Client TTFT median|Gain vs legacy|
|---|---:|---:|---:|---:|---:|
|legacy|32,768|1,808.68|1807.52–1810.31|18.1209s|+0.00%|
|legacy|65,536|1,787.27|1783.39–1789.37|36.6778s|+0.00%|
|rdma_dmabuf|32,768|1,866.55|1864.64–1893.88|17.5591s|+3.20%|
|rdma_dmabuf|65,536|1,831.95|1831.65–1834.07|35.7807s|+2.50%|

Every timed generated-token array and full final-position vocabulary hash matches its known input reference. All final inline/worker1 numerical samples also match. The fixed-order spotcheck does not replace balanced performance acceptance, and it does not establish an unpurged-filesystem first-request guarantee.

Cache receipt: `bulk-cache-20261205T030403Z`. A new private directory was used.

|Phase|Prompt tokens|Cached tokens|Uncached tokens|
|---|---:|---:|---:|
|cold|8,192|0|8,192|
|cold|12,288|0|12,288|
|cold|16,384|0|16,384|
|prefix|8,192|0|8,192|
|prefix|12,288|4,096|8,192|
|prefix|16,384|8,192|8,192|
|resume|16,384|12,288|4,096|

Staged prefix extensions and fresh-process direct-worker2 disk resume match their own cache-disabled references in every generated token and full final-position FP32 vocabulary hash. Prefix RAM/disk hits are not distinguishable; the restarted process proves persistence. This demonstrates cross-mode compatibility in this final build, not reuse across the original deployment ID namespace. Original caches were untouched.

Final feature checks: 60 API cases (20 each legacy, direct worker2, direct worker1), all mixed/C8/vision/boundary checks passed. Same-build legacy/direct2 solo decode changed +0.183% and largest mixed decode-event gap changed -0.106%. The mixed gate passed. Full logits proof: `results/overlap-final-validation-summary.json`.

## Final recovery and retained status

All 25 active experiment windows restored original production; longest total 852.7s, minimum availability interval 60.29s. Every work/recovery deadline remained 900/300 seconds, and no resource/recovery failure occurred. Three early engineering gate failures are classified in `overlap-final-window-audit.json`; their fixed gates were repeated. Dirty-source preflight refused before a Window; intentional chain holds occurred after successful restoration.

Retain the tools and optional transport mechanisms for research. Keep legacy/inline/inflight1/signal1/poll0 defaults and 4 MiB/window4. No geometry, signaling or pacing candidate met its selection gate; the primary engine result failed 5% and 2,000 t/s. No extended performance expansion or production promotion is justified.

Final host audits: `final-state-20261205T031434Z.json` passed all original-deployment, config, process, lock, residency, context/eight-stream and listener checks. `kernel-journal-check-20261205T031434Z.json` found no matching GPU fault/reset/aperture, OOM or RDMA kernel failures on either host. Timed final spotcheck minimum MemAvailable was 13.512 GiB Andromeda / 12.530 GiB Vivian, with zero sampled RDMA error deltas. The direct measurement moved 260,359,584,256 bytes across 6,338 gathers per rank with zero bulk staging-copy bytes and eight persistent registrations.
