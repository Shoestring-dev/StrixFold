## Current verified DMA-BUF delivery — 2026-12-06T09:14:39.227168+00:00

Matching clean `jmejiaperez` development checkouts on both machines: `94a86775ed39907d2a0927045ffc87ccb7fdfdc6` at `~/tfp/prefill-optimization/worktree`. Original checkouts and local files remain intact. The tested native/source bundle on both hosts is 7c845b7; production is restored to the captured 6f DMA-on configuration. New opt-in configuration files were prepared separately; no candidate was activated.

- 32,768 tokens: 1782.65→1798.16 uncached tokens/s; TTFT 18.3857→18.2271s. Mean window gain +0.737%, stage-adjusted interval [+0.514,+0.961]%; 12 pairs/4 independent ABBA windows.
- 65,536 tokens: 1763.86→1778.75 uncached tokens/s; TTFT 37.1623→36.8513s. Mean window gain +0.861%, stage-adjusted interval [+0.709,+1.013]%; 12 pairs/4 independent ABBA windows.

The separate CPU profile uses one producer region, a 25us pause and a 2048-row threshold. It reduces process CPU/token about 25–32% at 32K/65K versus its matching-binary busy-poll control, with short shared p95/decode/mixed/C8/vision guards passing. No throughput or wall-power gain is claimed; these savings cannot be added to the two-region speed result. Engine timing records have 0 cached tokens; filesystem caches were not purged. Final-position full FP32 vocabulary and generated IDs match. 147 build steps, 810 native tests and 23 offline control/analysis tests pass. ZIP/private cache restart and numerical screens through 262K pass; the latest near-million throughput is unqualified. The 2000t/s goal and DGX Spark parity remain unmet.

The extra 131K Engram helper screen was neutral/slightly slower (1696.32→1693.87t/s), despite 435,994 original rows completed remotely; keep it disabled. Markers, GU layout, four producer regions and alternative geometries did not establish better engine performance. Split-K remains unqualified without the missing independent oracle; numerical budgets remain unchanged.

Final recovery/source/native/object/config audit: `dma-gain-final-audit-20261206T091401Z.json`. Details and portable hashed evidence: [measured delivery](../worktree/tools/dsv41-hip/DMA-GAIN-RESULTS.md), [enabling and rollback](../worktree/tools/dsv41-hip/DMA-PREFILL-PROFILES.md), [source synchronization](../worktree/tools/dsv41-hip/CODE-SYNC.md). Earlier dated sections below are historical.

Kernel review: andromeda 0 matching fault/error lines, vivian 0 matching fault/error lines. Raw review is retained in results/dma-gain-final-kernel-review.json.


---

> Current continuation, 2026-12-06 00:00 UTC: New rawbaseline, balanced512TTFT,32K/65KearlyRX, public93Klookup and twoGPUreal-kernel records are stored under results/dma-*. Firstlook samples retained; no newproductiont/s orTTFT improvement accepted. Exactnumbers and limitations are in DMA-ON-IMPLEMENTATION.md. See [DMA-ON-IMPLEMENTATION.md](DMA-ON-IMPLEMENTATION.md). Earlier dated sections below remain historical.

# Benchmark results

Measured on the actual pair on 2026-12-04 UTC. The primary target of 2,000 uncached t/s has not been reached. Production remains at19e0e7d66b38; experimental binaries run privately on8181 with automatic recovery.

All primary rates below divide **uncached tokens by engine prefill time**, independently checked against per-request metric deltas. Cached tokens are zero. TTFT, response duration, decode, token arrays/hashes, input hashes, health and raw metrics are retained in results/*.jsonl. Eight streams remain configured; original quantization, Engram, DSpark, vision and full usable context1,046,510 remain enabled. Numeric inputs use seed20261203+size and reserve64 output tokens.

Cold here means no prompt-KV cache reuse. Engram filesystem pages warm naturally; no OS flush or cache deletion was performed. Slow first samples stay in the table. One-sample comparisons cannot establish a universal speedup or hardware ceiling.

## Fresh compiled original baseline and retained candidate

The original compiled diagnostics baseline changes no arithmetic. Original deployed short rates agree closely with it. The retained code9374911 uses4K solo/2K with another active stream, shared temporary buffers, right-sized allocations, and ordered/deduplicated buffered prompt reads. GPU kernels and precision remain unchanged.

| Variant | Prompt tokens | n | Median uncached t/s | Min–max |
|---|---:|---:|---:|---:|
| traffic-baseline | 4,096 | 3 | 1,650.9 | 1,545.4–1,653.4 |
| traffic-baseline | 8,192 | 3 | 1,720.7 | 1,685.1–1,723.7 |
| traffic-baseline | 16,384 | 3 | 1,736.3 | 1,715.8–1,736.7 |
| traffic-baseline | 32,768 | 3 | 1,728.4 | 1,708.0–1,733.0 |
| traffic-baseline | 65,536 | 1 | 1,705.0 | 1,705.0–1,705.0 |
| traffic-baseline | 131,072 | 1 | 1,338.0 | 1,338.0–1,338.0 |
| traffic-baseline | 262,144 | 1 | 1,556.0 | 1,556.0–1,556.0 |
| prefill-final | 4,096 | 1 | 1,681.7 | 1,681.7–1,681.7 |
| prefill-final | 8,192 | 1 | 1,767.1 | 1,767.1–1,767.1 |
| prefill-final | 16,384 | 1 | 1,818.5 | 1,818.5–1,818.5 |
| prefill-final | 32,768 | 1 | 1,821.8 | 1,821.8–1,821.8 |
| prefill-final | 65,536 | 1 | 1,795.4 | 1,795.4–1,795.4 |
| prefill-final | 131,072 | 1 | 1,743.3 | 1,743.3–1,743.3 |
| prefill-final | 262,144 | 1 | 1,446.7 | 1,446.7–1,446.7 |
| prefill-final | 524,288 | 1 | 1,378.8 | 1,378.8–1,378.8 |
| prefill-final | 786,432 | 1 | 1,425.1 | 1,425.1–1,425.1 |

Earlier same-algorithm parent7afc0f0 repeated262K at1652.8/1650.9t/s; the later final run gave1446.7, showing meaningful filesystem variation. The separate ordered-reader run1665.6 versus regressed unordered4K1227.3 is a35.7% gain **over that4K comparator**, not over original production. Original2K262K baseline1556.0 has only one sample. Reliable cold long-context gain over original is not yet established.

## Optional compact-row cache experiment

This feature is disabled by default, rejected for retention, and preserved on experimental branchd315979. It caches original FP8+scale bytes in bounded host memory, without reusing prompt KV or changing arithmetic. Budget512MiB allocates301,991,984bytes (~288MiB),1,048,576slots, and is monitored against the same8GiB available-memory floor. Cache-on/off comparisons use the same binary and CPU I/O timing flags; mode order and filesystem warming remain documented.

| Variant | Prompt tokens | n | Median uncached t/s | Min–max |
|---|---:|---:|---:|---:|
| row-cache512 | 16,384 | 1 | 1,817.9 | 1,817.9–1,817.9 |
| row-cache512 | 32,768 | 1 | 1,835.5 | 1,835.5–1,835.5 |
| row-cache512 | 131,072 | 1 | 1,705.4 | 1,705.4–1,705.4 |
| row-cache512 | 262,144 | 1 | 1,565.9 | 1,565.9–1,565.9 |
| row-cache512 | 524,288 | 1 | 1,475.1 | 1,475.1–1,475.1 |
| row-cache512-off | 524,288 | 1 | 1,511.8 | 1,511.8–1,511.8 |

Exact final-position FP32 vocabulary-logit SHA256 and generated token arrays match baseline through262K. Cache mixed/C8long/vision/boundary checks pass; first mixed max gap1.607s versus1.535s retained candidate is a single-run latency observation. Reduced read calls alone do not qualify a performance improvement.

## Separate workloads and validation

Public Spark-method input reconstruction is pinned to public commit74ac01362e96c1dc72df96737354ce408dceb272 and has11592/46810/93335/186773 tokens. It preserves the complete local chat template and uses one output token to match that public script's response-duration method. The paired comparison is reported separately below. Network, backend, stream count, replay-floor and timing denominator differences remain explicit.

Near-limit tests and final profiling completed. The complete-chat needle corpus preserves an early synthetic passphrase and ending question at1,046,446 input tokens with64 output positions reserved; it differs from the numeric-prefix corpus through786432. Original baseline1136.80t/s; instrumented retained1310.80t/s, both retrieve the passphrase and match full final-position vocabulary logits and generated IDs. Candidate ran second and profiling/order/filesystem effects limit causal gain attribution. Full20-case final API qualification, eight simultaneous8K prefills, image/boundary checks and private cache restart passed; see CORRECTNESS.md.

Resource and identity artifacts: results/resource-summary.json, results/run-manifests.json, raw profiles/*.jsonl and pinned source/binary/config/kit receipts. GPU kernel/copy attribution is available for original8K, earlier262K and retained1,046,446-token traces. Near-limit kernel union753.238s; exposed Engram-overlap idle6.343s; index+selection205.726s. See BOTTLENECKS.md for conditional bounds and overlap limitations. CPU/GPU/I/O intervals overlap and must not be summed. Runtime verbs error deltas remain zero in analyzed samples; separate host TCP retransmissions are recorded rather than described as zero network loss.

Rejected variants include larger RDMA slots, global-A experts,8K batches,KC2,dense128,descriptor RANDOM advice, 32-row experts with both4K/2K batches, compact row cache, and joint KC2+raw-LDS (residency capacity improved but throughput regressed). Their branches, failed gates and raw results remain preserved. No precision reduction, context reduction, cache deletion or production promotion occurred.

## Near-limit complete-chat corpus

| Variant | Prompt tokens | n | Median uncached t/s | Min–max |
|---|---:|---:|---:|---:|
| traffic-baseline-near-limit-needle | 1,046,446 | 1 | 1,136.8 | 1,136.8–1,136.8 |
| prefill-final-traced | 1,046,446 | 1 | 1,310.8 | 1,310.8–1,310.8 |

The prefill-final-traced entry is the separate1,046,446-token complete-chat needle request and was instrumented. The prefill-final table above uses numeric-prefix requests. See raw input hashes and labels; do not combine corpora into a context-scaling fit.

## Pinned Spark-style corpus, local pair

One output token; no KV-cache hits. Local timed requests replay pretokenized IDs through streaming /v1/completions; the public text/chat request includes server template/tokenization. That CPU preparation is outside the local response timer. One sample per variant/size, original first, candidate second; filesystem order is a confounder. Public rates divide prompt tokens by total response duration. This table reports that denominator alongside engine prefill, so they are not interchanged.

| Local variant | Tokens | Engine uncached t/s | Tokens / total response seconds | Engine seconds |
|---|---:|---:|---:|---:|
| traffic-baseline-spark-method | 11,592 | 1,367.0 | 1,366.7 | 8.480 |
| traffic-baseline-spark-method | 46,810 | 1,514.7 | 1,514.4 | 30.904 |
| traffic-baseline-spark-method | 93,335 | 471.2 | 471.2 | 198.080 |
| traffic-baseline-spark-method | 186,773 | 462.7 | 462.7 | 403.670 |
| prefill-final-spark-method | 11,592 | 498.2 | 498.2 | 23.266 |
| prefill-final-spark-method | 46,810 | 537.5 | 537.5 | 87.083 |
| prefill-final-spark-method | 93,335 | 541.6 | 541.6 | 172.329 |
| prefill-final-spark-method | 186,773 | 836.2 | 836.1 | 223.363 |

The public TP2 report lists2180/2200/2135/2044t/s at rounded11.6/46.8/93.3/186.8K; exact token counts and local templates differ slightly. CUDA kernels, two RoCE rails, four streams, replay floor and graphs/AIO configuration differ. This is a methodology-aligned reference, not a controlled hardware comparison. See DGX-SPARK-COMPARISON.md for pinned sources and limitations.

## Continuation evidence, 2026-12-04 14:55 UTC

Exact index and model-resident Engram replay completed; see [INDEX-IO-MICROBENCHMARKS.md](INDEX-IO-MICROBENCHMARKS.md) and results/index-micro-summary.json. Index query streaming increased resident capacity but regressed measured kernel times; no new HIP index variant selected. A public93335 trace now quantifies storage-related idle; earlier statements that this trace remains future work are superseded. First-layer-only Engram same-binary tests showed no repeatable gain; keep defaultfalse, see [READ-AHEAD-EXPERIMENT.md](READ-AHEAD-EXPERIMENT.md). These experiments preserve numerical precision, original Engram and all production features.

Independent expert job partition4603a14 is undergoing native/host/runtime validation; it preserves64-row jobs while selecting32-row kernels only for existing jobs<=32. It is not the rejected forced32 policy. Read [EXPERT-HYBRID-EXPERIMENT.md](EXPERT-HYBRID-EXPERIMENT.md) and PROGRESS.md for current evidence/status. Original selected9374911 remains the review candidate; no promotion or2K claim.

<!-- continuation-final:begin -->
## Continuation completed — 2026-12-04 15:25 UTC

**The 2,000 uncached tokens/s target remains unmet.** None of this continuation's performance policies is selected or promoted. The retained source remains `9374911`; its 19-commit patch package and checksums are unchanged.

| Experiment | Measured result | Decision |
|---|---|---|
|Exact index variants|Query streaming increased resident capacity to 3–4 blocks but reduced median relative kernel speed by about 9.6–10.8%; unroll variants had no consistent win|Exclude variants; preserve validated probe tools|
|First-layer Engram prefetch|Warm 93,335-token off/on repeats: 1,782.75 / 1,780.73 t/s. Larger instrumented on/off: 1,092.87 / 1,566.12 t/s|Keep disabled; order and I/O service effects remain unresolved|
|Expert job partition|Same-binary medians: 16K, 1,837.53 → 1,705.26; 32K, 1,818.20 → 1,702.70 t/s; three samples per mode/size|Reject: 7.20% and 6.35% lower throughput|
|Activation LDS swizzle|Residency 2 → 3 blocks, VGPR 251 → 233, LDS 45,312 → 41,216 bytes, no scratch; medians 1,800.57 / 1,774.79 t/s at 16K / 32K|No demonstrated throughput gain; exclude|

All primary comparisons count only uncached tokens. Filesystem pages warmed naturally; no cache was flushed or deleted. The same-binary expert comparison isolates the mode flag; the LDS comparison uses different binaries and sequential run order. Diagnostic histogram mode synchronizes each MoE and changes overlap, so its throughput is not acceptance evidence.

The three tested policies passed 25 additional full final-position FP32 vocabulary-logit comparisons: prefetch and hybrid through 131K, swizzle through 32K plus mixed 65K. Sixteen additional mode-control hash comparisons and paired output IDs also pass. Eight simultaneous 8K prompts, mixed decode, both vision cases, and all nine ZIP boundary cases pass for each policy. Prefetch and hybrid separately passed all 20 API qualification cases with zero skips. These are repeated-input checks, not a claim about every activation or an independent million-token qualification of rejected variants.

The retained near-limit result remains 1,046,446 uncached tokens at 1,310.8 t/s with timestamp instrumentation; original code measured 1,136.8 t/s uninstrumented and ran first. The observed 753.24-second kernel union requires at least about 30.5% less kernel time to fit a 2K t/s budget, even with all observed idle removed. This conditional implementation bound does not establish a hardware impossibility ceiling.

Production `19e0e7d66b38` is restored on both hosts with original configuration/current links, both real rank processes, GPU locks and model residency, eight streams, and usable context 1,046,510. A fresh uncached request returned “Paris.” No benchmark/build controller remains active. Final journals contain no matching GPU fault/reset/aperture/OOM/MLX5 failure signatures. Resource analysis covers 560 request-host intervals with zero new verbs-error rows; recent continuation minimum available memory is 12.219 GiB. Host TCP retransmission counters remain separate and are nonzero in some runs.

Evidence: `results/final-state-20261204T152543Z.json`, `results/kernel-journal-check-20261204T152258Z.json`, the latest `results/final-production-probe-*.json`, `results/continuation-numerical-verification.json`, `results/continuation-mode-control-verification.json`, and `results/run-manifests.json`.

The current worktree is clean tools-only branch `4398815`, with inference identical to retained `9374911`. All experimental branches and patch packages are preserved. Mutable `worktree/zig-out` contains the last experimental build; use pinned immutable bundles or rebuild the chosen source. The original checkout, local patches, models, tables, and caches remain preserved. No package, firmware, kernel, IOMMU, clock, or network setting changed.

See [index/I/O probes](INDEX-IO-MICROBENCHMARKS.md), [Engram decision](READ-AHEAD-EXPERIMENT.md), [expert comparison](EXPERT-HYBRID-EXPERIMENT.md), and [LDS layout](LDS-SWIZZLE-EXPERIMENT.md). The [deployment](DEPLOYMENT.md) and [rollback](ROLLBACK.md) drafts refer only to `9374911`; permanent activation still requires separate approval. Current evidence supports holding promotion.

<!-- continuation-final:end -->

## Default-off diagnostic control, 2026-12-04

The reference is the already-retained937 implementation, not a new original-production A/B. Both cases use the same 32768 raw token IDs, zero cached tokens, 64 output budget, eight-stream/full-context configuration, original Engram/quantization, and byte-identical GPU manifests. Three repetitions each; no profiler or CPU trace.

| Bundle | Engine t/s median (min–max) | Engine prefill median s | TTFT median s (min–max) |
|---|---:|---:|---:|
| retained937 reference | 1831.94 (1817.17–1836.27) | 17.887024 | 17.891174 (17.848939–18.036687) |
| diagnostic v2, tracing off | 1809.42 (1786.77–1832.75) | 18.109630 | 18.113316 (17.883221–18.343399) |

The diagnostic build median is 1.23% lower, with overlapping sample ranges. Candidate ran first; filesystem and thermal state evolve. Do not attribute the median gap to instrumentation or claim zero overhead from three samples. No new throughput/TTFT improvement is established. Exact continuations and all full final-vocabulary hashes agree. Profiling rates are diagnostic only. Raw-ID TTFT omits text tokenization and busy-server admission queues. Full control also passes API20, C8, mixed load, vision and boundary checks. See `results/research-control-comparison.json`, [pipeline diagnostics](PIPELINE-DIAGNOSTICS.md), and [matched storage](STORAGE-MATCHED-RESEARCH.md).


## 2026-12-04: opt-in bulk RDMA implementation

Same-binary,3repeats, numeric input,64output tokens, cached_tokens=0, warmed filesystem allowed:

|Mode|32K t/s|32K TTFT|65K t/s|65K TTFT|
|---|---:|---:|---:|---:|
|legacy|1829.65|17.913s|1801.86|36.378s|
|rdma_dma|1835.41|17.859s|1809.76|36.220s|
|rdma_dmabuf|1859.06|17.630s|1831.81|35.784s|

V2 f0893ba measured; v3 e823343 adds error/teardown fixes and is qualified separately.18/18 generated64-token arrays and21/21 full final-vocabulary hashes equal. See results/bulk-20261204T193622Z-engine-summary.json and -requests.csv, and BULK-RDMA-RESULTS.md for variability, microbenchmarks and interpretation. Target2Kt/s and5%gate remain unmet.

Final runtime 2c39acb, reverse-order 3-repeat comparison: legacy 32K 1802.86t/s, 18.179s TTFT vs direct 1870.63, 17.521s (+3.759%); 65K 1791.54, 36.588s vs 1841.97, 35.587s (+2.815%). Exact outputs, cached0. Machine data: results/bulk-cache-20261204T202656Z-performance-summary.json. Staged→fresh-direct cache resume 16384/cached12288/uncached4096 passes.


## 2026-12-05 03:14 UTC: RDMA overlap continuation

New balanced ABBA:32K1823.64→1860.98t/s, clientTTFT17.9731→17.6120s;65K1798.17→1835.27t/s,36.4549→35.7161s. Six measured/context/mode after predefined warmups, exact logits/tokens, failed5%/2K. Final-runtime fixed-order3-repeat and inline/worker1 controls are separate in RDMA-OVERLAP-RESULTS.md.

## Two-tile same-process crossover, completed04:13UTC
Six matched pairs/context, three seed blocks, declared lookup warmups, zero engine cached tokens. All24pairs improved; exact tokens/full FP32 vocabulary and API19 checks passed. Nativee6ae547, controller3be7657. Source and artifacts match on both hosts.
| Tokens |1tile t/s|2tiles t/s|1tile TTFT s|2tiles TTFT s|Paired gain% (95% seed-block interval)|
|---:|---:|---:|---:|---:|---|
|4096|1700.84|1723.93|2.409|2.377|+1.103 [+0.394,+1.817]|
|8192|1747.89|1764.54|4.689|4.644|+0.983 [+0.466,+1.503]|
|16384|1763.86|1779.32|9.291|9.210|+0.885 [+0.348,+1.425]|
|32768|1766.85|1781.77|18.550|18.395|+0.832 [+0.798,+0.866]|

CI is across three balanced seed blocks within one native process. Independent-window,65K,feature/cache and shared-decode confirmation remain before production retention. The0.832%32K estimate is a paired geometric effect; the ratio of pooled medians can differ. Traces/counters confirm7280actual partial gathers/14560published regions. This does not meet2000t/s.

## Independent65K tile confirmation,04:26UTC

Six more pairs all improve. Paired effect+0.842% (95% seed-block interval+0.553 to+1.132%). Median t/s1751.18→1765.10; TTFT37.432→37.137s. Exact full FP32 vocabulary/token hashes pass. This is an independent native-process window at65K, same immutablee6build. Combined4K–65K series30/30pairs improve. General shared-latency/C8/vision/cache gates, four-tile/geometry comparison and longer contexts remain. Goal2000t/s not reached.


2026-12-06T04:46:48.344052+00:00 — Same-process cadence25 guard dma-poll-cross-20261206T042652Z-poll25 completed with clean6f recovery. Exact full FP32 logits/tokens, decode0.99969, long mixed gap1.00326, C8 and vision pass. 4K shared p95 ratio1.00162;512 p95 ratio1.04593 fails2% latency guard. CPU interior4K shared medians seconds/1000tokens: Andromeda1.04298→0.79692 (-23.59%), Vivian0.94032→0.65041 (-30.83%); zero sampledRDMAerrors. Efficiency is observed, profile remains unqualified. Native unchanged e6ae547. poll10 follows. Controller53bac55 adds same-process partial producer shared/solo/long-mixed/C8/vision qualification; no activation.


2026-12-06T04:51:55.817077+00:00 — Cadence10 same-process guard dma-poll-cross-20261206T043803Z-poll10 also fails short latency:512 p95+9.03%, short background gap+5.18%;4Kp95-0.38%, solo decode ratio0.99972, long mixed gap1.00419. Full FP32 logits/tokens, C8 and vision exact/pass; clean6f recovery. Both10/25 remain unqualified despite CPU savings, so the selected baseline cadence stays0. Exact producer-overlap qualification continues; private geometry/ZIP/cache/long-context controllers are committed and queued after the existing serialized suite.


2026-12-06 05:03UTC — Bounded four-gram leases8reader repeated real-text screen completed dma-steal-screen-20261206T044912Z. Six samples/mode:32K1770.841→1767.958t/s (-0.163%),TTFT18.50835→18.53883s;65K1746.965→1746.099t/s (-0.050%),TTFT37.52187→37.54016s. Full FP32 vocab/tokens exact, original6f restored without errors. No repeated-prefix performance gain. First-look new-text screen follows after62seconds verified ready service. Synthetic standalone16reader correctness passed, but no model16reader performance qualification is justified yet absent a demonstrated exposed helper bottleneck. Unqualified defaults remainoff.


2026-12-06 05:26UTC — Four-region grid dma-tile-cross-20261206T051023Z-tiles4 completed with exact full FP32 logits/tokens and API19 checks, clean6f restoration. Paired effects versus1region: 4096 -0.523% CI[-6.853, 6.238], 8192 1.124% CI[-2.022, 4.372], 16384 1.003% CI[-1.229, 3.286], 32768 1.013% CI[0.544, 1.484]. Short-context intervals include0; one4K candidate sampleTTFT2.635s versus2.432s control is retained, not discarded (other five4Kpairs improve).32K+1.013%CI[.544,1.484] is positive, but a direct superiority of4 over2 is not established.65K four-region confirmation follows;2 remains the stable candidate for full qualification.


2026-12-06 05:26UTC — First-look Engram8 screen dma-steal-firstlook-20261206T050346Z completed.16K median1681.697→1712.511t/s,TTFT9.7554→9.5706s; six different-input family/seed blocks geometric+2.056%CI[-3.586,+8.027]. Six timed-on inputs replayed off match exact tokens/fullFP32 logits.254549 original rows remotely completed across the complete model run. Inconclusive speed, filesystem unpurged/global row overlap unknown; no first-look cold-table or hardware-replacement claim and no production retention. Clean6f recovery.


2026-12-06 05:37UTC — Four-region65K completed dma-tile-cross-20261206T052536Z-tiles4:1748.112→1763.254t/s,TTFT37.4973→37.1753s, paired+0.858%CI[.718,.998], exact tokens/fullFP32. Essentially the same65K effect as2regions (+.842%);4region superiority is not established, with short-context intervals including0. Continue2region retention checks. Resource reducers for all four producer crossover windows and both Engram performance screens contain312 request-host intervals and0 RDMA-error rows. CPU reduction scripts ran during the completed-window recovery gap rather than measured requests. Original source trees remain preserved; additional source handoff will include a clean identical jmejiaperez checkout on Vivian through an SCP Git bundle, without replacing its original checkout. Adaptive branch merged only the reproducibility tools from perf/dmabuf-kernel-gain; its zig subtree remains identical to native source1293c00. No performance-default or permanent production change.


2026-12-06 05:50UTC — Two-region independent reverse grid dma-tile-cross-20261206T053802Z-tiles2-reverse passed exact fullFP32/token/API19 checks and restored6f. Two extra pairs/size give effects4K+.855%,8K+.893%,16K+.958%,32K+.811%,65K+.695%; every tested size positive again. Total8pairs/size across independent windows. Equal-process clustered intervals in results/dma-tile-two-process-confirmation.json avoid counting repeats as independent processes; only2clusters produce broad intervals at4K/65K. Fixed-startup ABBA against production remains queued. Shared/solo/long-mixed/C8/vision guard follows after62seconds ready; no production promotion.


2026-12-06 06:11UTC — Selected2region24case core/long-mixed guard raw data passes. Original dma-tile-latency-20261206T055457Z stopped on reserved work budget beforeC8, then restored6f cleanly; no limit extended. Offline regrade uses156completed records and157ordered full-logit entries (one declared background start), verifies all exact tokens/fullFP32 and cache0, preserves original failed receipt. Core-qualified JSON:512p95ratio.989345,4K1.001597, shortbackgroundgapratios.818004/1.003504,solo decode51.5885→51.6648t/s (1.001480). Completed long-mixed maximum-gap ratio.787752 (one pair; guard observation, not a confidence-qualified latency improvement). MissingC8/vision now run in separate dma-gain-followup-20261206T060919Z-tiles2. Corrected followup tool keeps reserve intact. No default or production promotion.


2026-12-06 06:14UTC — Selected2region C8/vision followup dma-gain-followup-20261206T060919Z-tiles2 passed, complete clean6f recovery. Composite results/dma-tile2-shared-guard-qualification.json hashes the known-reserve core regrade and new functional receipt; short p95/solo decode/long-mixed/C8/vision all pass. No samples or failed receipts overwritten. Next cache/ZIP,131K/262K and fixed-startup production comparison remain. No production promotion.


2026-12-06 06:22UTC — Private ZIP/cache qualification dma-tile-cache-20261206T061450Z-tiles2 passed26requests:11uncached boundary/input lengths (1vs2regions), cached8K→12K→16K extension and fresh-process16K resume. Exact all generated tokens and fullFP32 vocabulary hashes; prefix cached counts0/4096/8192, restart12288 of16384. Original cache roots untouched, new private128MiB state+64MiB writer budget. Clean6f restoration. Next131K and262K are explicitly single-pair numerical/performance screens (no confidence claim). Fixed-startup final trial minimum65sec is based on observed~38sec65K requests pluscleanup; timeout105sec,15min work/5min recovery watchdog and8GiB guard remain unchanged. This prevents conservative per-step admission from wasting an otherwise sufficient final minute. No deadline extension.


2026-12-06 06:30UTC —131K raw pass dma-tile-cross-20261206T062103Z-tiles2: firstwarmup1125.96t/s,116.420s; control1443.16t/s,90.835s; candidate1555.35t/s,84.284s. Exact tokens/fullFP32, onepair/noCI, cannot attribute7.77% to tiling amid lookup warming. Resource averagescontrol→candidate: Andromeda3.10→2.80GB physical reads, GPUbusy78.89→85.90%; Vivian.07→.00GB,79.99→86.60%. RDMA~10.4→11.2Gb/s eachdirection,0errorrows. Source-specific evidence of long-context rank1IO exposure justifies one extra already-built lease8screen after final static trials, not repeating the earlier GPU-bound warm32/65K result. Addedsteal_long_screen f371fd5:131K twofull declaredwarmups thenABBA4measures, exactfullvocab/tokens, same auxiliaryallocs, verifier0, stats1. It remains only a screen (2samples/mode), no speed/combined-tilingclaim. Queue gain-steal-long waits for final65Kstaticcleanrecovery+62sec; no new native build or changes to either machine. Static/cadence/geometry sequence remains serialized.


2026-12-06 06:44UTC —262Kscreen dma-tile-cross-20261206T062840Z-tiles2 passed exacttokens/fullFP32 and clean6f recovery. Warmup1636.046t/s,160.255s; control1631.784t/s,160.676s; tiled1639.863t/s,159.885s (+.495%onepair, noCI). KV/diskpromptcache0, filesystem unpurged. This contrasts with strong131K lookupwarming and is not proof of a general large-context speedup. Numerical/transport correctness now exercised through262K with capacity/context unchanged. Conditional constant16MiB/ticket geometryscreen active: microGPU patterns passed2/8 and8/2, mirrored six-process model order4/4,2/8,8/2,8/2,2/8,4/4 with3measured+declaredwarmup each. No promotion or2Kclaim.


2026-12-06 07:00UTC — Adaptive offline build dma-adaptive-build-20261206T065339Z passed147/147steps,810/810tests. Immutable dma-adaptive-cadence-v1 source7c845b73210d63aa71094fb6385dc3afce703ac8 (native changes1293c00, later tools only),178nativefiles,1795sourcefiles, archiveSHA b155ef867a932620a860ab3ce46505b58d2d321e9ea17c65f4936755eccc40bb. Entire native/source copies verified on Vivian; no Vivian compile.6f recovery verified. Read-only ELF comparison maps objects by logical origin (content-hash filenames differ): all13HIP .text sections and all source inputs exactly equal tile-v2. Container hash/string/symbol tables differ; no deployed object rewritten. Proof results/dma-adaptive-vs-tiles2-elf-sections.json. New artifact's numeric GPU kernels therefore unchanged from tiled-v2; optional CPU cadence policy remains pending live gates. Active source clean7c845b7. Geometryscreen finished:4/4 median1785.133t/s;2/8 1780.618 (-.253%);8/2 1784.763 (-.0207%); all exacttokens/fullFP32. Keep4/4. Next newartifact partialGPU/faultgates, original6f default-control, adaptive24casecore+separatefunctionalguards, CPU/TPS crossover, fixedstatic32/65K, and evidence-motivated oldartifact8lease131Kscreen. No promotion or2Kclaim.


2026-12-06 07:22UTC — Adaptive large-chunk policy core dma-adaptive-poll-20261206T070839Z-poll25-min2048-tiles1 passed24cases per512/4096 size, sixsolo-decodepairs, exact fullFP32 logits/tokens and clean6f recovery. Requested0vs25 filtered bynativeMIN_ROWS2048:512p95ratio1.012142,4K1.000045; shortBGgapratios.948795/.960018; solo decode ratio.995243>=.98. This fixes the earlier static10/25 small-request guard failure without removing fences/activeCQ progress. It remains an efficiency candidate: separate mixed/C8/vision and longchunk CPU/TPS qualifications pending. Oneproducer region; do not add its possibleCPU savings to tiled2speed gains. Baseline default-control070145 exact4/32K/API19; unqualified onepairTPS-.315/-.130%, no new speedclaim.


2026-12-06 07:37UTC — Adaptive efficiency grid072628 completed exactFP32/tokens/API19 and clean6f recovery. TPS4K paired+.0237%CI[-.846,.901],32K+.0721%CI[-.0719,.2163]: no speedclaim, comfortably within2%regression guard. CPU reducer results/dma-adaptive-prefill-20261206T072628Z-poll25-cpu-effects.json:32KAndro-29.306%CI[-30.172,-28.430],Vivian-29.791%CI[-31.545,-27.992]; mediansCPU-sec/1000tokens.72616→.51432 and.66245→.46461.4KpairedCPU-32.90%/−26.84%, wider interior-sample intervals.0RDMA-errorrows. These are producer1, poll25filteredbelow2048, separate from producer2speed.65Kreverse2pairs confirmation next. Policycore070839andfunctional072019passes includesmixedgap1.007084,C8/vision. Historical same-process API cases inherited finalAcontrol; explicit candidate selection fixed in later tool-only7b84109/cad668f. Staticfinal0034a0c uses publicconstanttile2 and movesAPIchecksafteralltimingblocks to avoid cache/thermal timing bias. Currentrunning072628 loaded7c source remainsprovenancecorrect; no performance dataor nativecode changed.


2026-12-06 07:49UTC — Adaptive65K reverse073643 passed exactFP32/tokens and clean6f recovery. TPS1765.156→1766.034(+.0496%two-pair estimate,no speedclaim);TTFT37.1350→37.1169. CPU/1000tokensAndro.72905→.54776,paired−24.867%CI[-25.469,-24.260];Vivian.66654→.45501,−31.733%CI[-35.229,-28.049].0RDMAerrorrows. Composite results/dma-adaptive-efficiency-qualification.json passes source-matched busy-pollcontrolCPU reduction, throughput/shortp95/decode/mixed/C8/vision guards. Do not present it as a measured CPU comparison against old6f or combine with2tile speed; public speed/cpu configurations are separate. Draftscripts/prepare-dma-prefill.draft.sh preflightsBash+embeddedPython and now includes qualifiedCPUprofile, but has not generated/activatedconfigs. Its final release waits staticproduction comparison; configcreation0600, idempotent, nativehashverifiedboth, freshcacheROOT, env appendedafterWRAP, no modelstart. OriginalVivian hardwareclockfix2bb128e is verified ancestor of7c, as are the preserved customAPI/source base changes. Finalstatic32K ABBA currentlyblock2; functionalAPI runs in a separate candidateprocess aftertimings. Thenstatic65K and oldartifactlease8longscreen; no pending production-promotion approval, no GitHubpush.


2026-12-06 08:04UTC — Final fixed-startup32K ABBA completed:6paired observations/fourprocesses,6f baseline1777.403→selected1793.662t/s,TTFT18.44007→18.27305; paired+.88171%,process-pair95%CI[-1.994,+3.842],inconclusive withonly2clusters. API19/exactFP32/tokens and recovery pass.65Kinitial active. Predeclared confirmation expands eachcontext to12pairs (three more reps1 ABBAwindows), then24onlyifinconclusive; CI clusters independentwindow means, not repeatedrequests, with97.5%stageintervals at12/24 for95%coverage across thetwo checks. Queueafterexisting131Klease8screen, eachcleanrecovery+62sec. No nativechange/rebuild. Portableimplementation/enablingdocs updated to distinguish separateCPUprofile and producer2speed, immutable7cbuild, preservedcacheROOT and captured6f rollback. Releasableconfigscript willprepareonly, noactivation.

2026-12-06 08:11UTC — Initial65K fixedABBA completed:1758.452→1774.997t/s,TTFT37.27721→36.92936;+.92096%CI[-3.442,+5.482]withonly2processpairclusters, exactFP32/tokens/clean6frecovery. Bothcleanjmejiaperez checkouts nowe5865fd throughSCPbundleSHA743717130442fe3e119f90535304fc31501c22e3fcb76a5d03bd8b13d23c7dce, originaltreesuntouched. Resource32/65K48host/requestrows:0RDMAerrors,GPU~95%,verbs~12.7–13Gbps/dir,minimumMemAvailable13.38GiBAndro/12.42Vivian; smallhostswapincrementsretained(33–134pagesacrosscells). LonghelpercontrollerinitialNameError missingPath import occurredBEFOREWindow/anyproductionaction; originalfailedstdoutretained. AddedPath import+modulepreflight, committed/relaunchedwithseparateretrylog. Confirmationwaitsrealcompletedhelperreceipt,stillpending,no prematurewindow.


2026-12-06 08:28UTC — Longhelper131K completed clean6f recovery.435994originalrows remotelycompleted, exacttokens/fullfinalFP32vocabulary; median1696.315→1693.875t/s (−.14388%), TTFT77.28265→77.39413. No retention. ResourceAndrooff physicalreads2.942/.692GB vs on1.431/.764GB; Vivianoff0/0GB vs on1.108/.289GB, GPU~94.4–95.2%both, errors0. IOdoesnotimplyexposedstall and warming/orderconfoundsremain. Finalstaticconfirmationfirstextra32K window082140 active; managerplan54e07d4 runs3extraABBAwindows/context(reps1) to12pairs/4windowclusters, then6extraonlyifstage-adjustedCIincludes0 to24/10clusters. Nevermodifyresearch_window.pyactive.

Autofinalizer newtmuxgain-final-handoff runsW/scripts/finalize_gain_handoff.sh: waitsbounded4hforcleanconfirmationcompletion(markerinreports/dma-gain-static-confirmation.log), offlinefinalize_dma_gain_delivery.py recomputesstats/provenance, createsportableJSON/evidence+resultsMD, releasesprepare-onlyBashscript(SPEEDenabledonlybothcontextsqualified), runs23offlineunit tests, commitsresearchbranch, FFmergesjmejiaperez, SCPGitbundle+FFViviannewcheckout, preparesCPU(+speedifqualified)configs0600ONLY, final_dma_gain_audit againstlatestactual6fsnapshot. NOcandidateactivation. Logreports/dma-gain-final-handoff.log. Needinspect/correct anyscriptfailure; don'trepeatGPUqualificationunnecessarily. Finalizedportableformat/14persistentreportfrontsummaries/journals/owncontrollercleanup stillmanualaftermarker. Currentresearchbranchf7868b1, nativezig==7c; operatorandVivianjmejiaperez bothclean e5865fd alreadymirrored (receipt+19Mbbundle), originalsunchanged. Latesttoolsparserhandlesnewtracekind25(regressiontest4pass). Finalbuildnativealready147steps/810tests.
