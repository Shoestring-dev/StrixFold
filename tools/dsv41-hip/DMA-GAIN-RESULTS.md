# DMA-BUF prefill results — 2026-12-06

This document measures the **increment from previous DMA-on 6f to 7c**.
The fixed original-production reference is 19e0e7d. See
[original-to-current measurements](ORIGINAL-TO-CURRENT.md) and
[regression tracking](PERFORMANCE-REGRESSIONS.md) for the
separate three-way cumulative comparison; these incremental percentages are
not the complete original-to-current gain.

Direct DMA-BUF was already enabled in the captured production baseline 6f2c542. The new tested native build is 7c845b7; later commits contain tools, documentation and evidence. Original source trees, model files, Engram tables and cache roots are preserved. No candidate was permanently promoted.

## Fixed public profiles versus captured production

| Prompt tokens | Baseline tokens/s | Two-region tokens/s | Baseline TTFT s | Two-region TTFT s | Mean paired window gain | Stage-adjusted interval | Pairs / independent windows |
|---:|---:|---:|---:|---:|---:|---|---:|
|32,768|1782.65|1798.16|18.3857|18.2271|+0.737%|[+0.514%,+0.961%]|12 / 4|
|65,536|1763.86|1778.75|37.1623|36.8513|+0.861%|[+0.709%,+1.013%]|12 / 4|

Each independent window restarts four processes in ABBA order, with a retained warmup per process. Confidence uses window means, not repeated requests as independent samples. Two predeclared checkpoints 12/24 use 97.5% intervals for at least 95% coverage across those two checks per context. Pooled medians and the mean paired window effect are different estimators. Both binaries use isolated port 8181 API with both prompt-cache tiers disabled for timing; all reported timed tokens are uncached and filesystem caches were not purged. Enabled-cache behavior is qualified separately, and the prepared operator configurations preserve their original cache quotas. Inputs are frozen token-ID arrays sent to the completions endpoint; chat tokenization costs are outside this experiment. TTFT is client time to first nonempty streamed text; engine throughput uses its separately validated prefill timer.

## Separate CPU profile

With one producer region, 25 µs producer pauses for incoming chunks of at least 2048 rows reduce process CPU/token by about 25–32% at 32K/65K versus the same new binary busy-polling. At 32K, median CPU seconds per 1000 tokens changed from 0.72616 to 0.51432 on Andromeda and 0.66245 to 0.46461 on Vivian. At 65K, they changed from 0.72905 to 0.54776 and 0.66654 to 0.45501 respectively. No throughput increase or wall-power saving is claimed, and this is not an old-production CPU comparison. Do not add these savings to two-region speed gains.

Qualification passed: 512-token shared p95 TTFT ratio 1.012142, 4096-token ratio 1.000045, solo decode throughput ratio 0.995243 and mixed maximum gap ratio 1.007084. Eight-stream concurrency and vision checks passed. Static 10/25 µs without the small-chunk filter failed short p95 guards and remain unselected.

## Numerical and stability coverage

147/147 build steps and 810/810 tests pass. Both-rank GPU-produced patterns, odd sizes, delays, ticket wrap and actual partial-publication faults pass. Final-position full FP32 vocabulary hashes and every generated ID match controls. Selected two-region checks include shared/solo/mixed decode, C8, vision, tools/reasoning/DSpark/API, ZIP boundaries, private cache extension and fresh-process disk restart. Screens extend through 262K; latest near-million-token throughput is not qualified, with configured capacity unchanged. Failed controllers, budget stops, warmups and outliers remain in raw records. No GPU fence was removed.

## Other results and limits

Four producer regions and the 2MiB/window8 or 8MiB/window2 geometries did not establish a better profile than two regions with 4MiB chunks and window 4. Each geometry keeps 16MiB in flight per ticket. Coherent host markers and the checked GU register rename did not establish an engine throughput gain. Bounded original-row Engram leases passed byte/numerical gates but do not have a confidence-qualified speed result. Split-K remains unqualified because the historical independent oracle 1067cf0 is absent; numerical budgets were not widened.

The extra 131K helper screen measured 1696.32→1693.87 tokens/s, TTFT 77.283→77.394s (-0.144%). Two measurements/mode after two declared warmups are a screen, not a confidence-qualified gain. Tokens/full logits match. Its resource file records the actual I/O exposure; earlier storage imbalance cannot be assumed for this repeat.

The 2000 uncached tokens/s objective and dual DGX Spark parity remain unmet. Current 32K/65K samples show about 95% GPU activity and 12.7–13 Gb/s RDMA traffic/direction with no sampled RDMA errors. Compute and input-dependent lookup I/O remain relevant; overlapping counters/timers cannot be added into an exclusive critical-path breakdown.

## Code and activation

Matching clean jmejiaperez checkouts are delivered at `~/tfp/prefill-optimization/worktree` on both hosts using a hash-verified SCP Git bundle. Original checkouts remain intact. The tested immutable native/source bundle already matches on both hosts; Vivian was not rebuilt. See [code synchronization](CODE-SYNC.md), [profile preparation and rollback](DMA-PREFILL-PROFILES.md), and [implementation](DMA-GAIN-IMPLEMENTATION.md). Preparation creates separate configurations only; activation is an explicit operator action.

Portable summaries, numeric observations, vocabulary digests, artifact identity and component hashes are under `evidence/dma-gains-20261206/`. Complete raw logs, prompts, first-look/warmup/failure receipts and resource samples remain under `~/tfp/prefill-optimization`.

Assembled UTC: 2026-12-06T09:12:31.382192+00:00
