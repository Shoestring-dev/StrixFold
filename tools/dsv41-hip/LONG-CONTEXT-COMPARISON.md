# Exact 120K–1M original-production comparison

Latest index-row pilot: [DMA-on measured results](DMA-INDEX-ROWS-RESULTS.md). Same-artifact off/on observed +1.375% at131K; stricter confidence remains inconclusive. Original references and historical tables below are unchanged.

> These measurements remain frozen for native 7c. The current branch also contains a subsequent source merge and the off-by-default [index-row experiment](DMA-INDEX-ROWS.md), which have no new inference performance qualification. The original production reference and the numbers below are unchanged.

All **24 requests** completed: exactly **120000, 250000, 500000 and 1000000
uncached prompt tokens**, two first-after-start observations per mode/context,
64 output-token reservation. The original reference is **19e0e7d**; both branch
modes use **7c845b7**. Later `jmejiaperez` commits contain tools, documentation and
evidence; the tested native source has not changed. Original deployment files
and configuration remain unchanged. The captured **6f DMA-on** service was
restored after every window; it is the recovery identity, not the measurement base.

## Uncached prefill throughput

Medians in tokens/s, from the engine's prefill timer:

| Prompt tokens | Original production | Branch DMA-off | Branch DMA-on |
|---:|---:|---:|---:|
|120,000|1,117.56|1,650.95|1,643.49|
|250,000|1,113.86|1,591.37|1,511.37|
|500,000|970.91|1,419.71|1,459.51|
|1,000,000|995.42|1,261.88|1,293.86|

## Time to first token

Medians in seconds, from client request start to first nonempty streamed text:

| Prompt tokens | Original production | Branch DMA-off | Branch DMA-on |
|---:|---:|---:|---:|
|120,000|110.307|72.706|73.226|
|250,000|226.289|157.124|166.680|
|500,000|524.475|352.546|343.133|
|1,000,000|1,004.750|792.586|773.565|

The branch is faster than original production in these observations. **DMA-on
is not consistently faster than DMA-off**: its median is slightly lower at
120K, lower at 250K, and higher at 500K/1M. It won both 500K and both 1M
passes. Two observations with variable I/O/system state do not establish a
precise small gain or regression, or isolate transport from the other changes.
No sample reached **2000 uncached tokens/s**; dual DGX Spark parity is not proven.

## Observed ranges

All primary observations are retained. Two-value medians are averages; throughput
and TTFT medians are calculated separately. They need not be exact reciprocals.

| Tokens | Mode | Min–max tokens/s | Min–max TTFT s |
|---:|---|---:|---:|
|120,000|original|935.81–1,299.31|92.370–128.245|
|120,000|dma_off|1,634.06–1,667.84|71.962–73.450|
|120,000|dma_on|1,558.17–1,728.82|69.425–77.027|
|250,000|original|1,013.93–1,213.80|205.992–246.585|
|250,000|dma_off|1,588.63–1,594.10|156.853–157.395|
|250,000|dma_on|1,381.03–1,641.71|152.307–181.053|
|500,000|original|840.60–1,101.22|454.087–594.862|
|500,000|dma_off|1,377.50–1,461.93|342.063–363.029|
|500,000|dma_on|1,403.79–1,515.22|330.033–356.232|
|1,000,000|original|988.40–1,002.45|997.661–1,011.838|
|1,000,000|dma_off|1,255.65–1,268.10|788.669–796.502|
|1,000,000|dma_on|1,258.61–1,329.10|752.489–794.642|

## Method and limits

Two logical blocks use ABC then CBA order: A=original, B=DMA-off, C=DMA-on.
Each mode has its own restarted process and recovered window, with one full
request. There is **no full-size warmup**; a 42-token readiness probe is excluded.
Both prompt-cache tiers are disabled and every timed token is uncached.
Filesystem pages remain **unpurged**, so these are cold-process/prompt-cache
measurements, not proof of cold SSD-page behavior. Do not pool them with the
[earlier 4K–65K warmup-based comparison](ORIGINAL-TO-CURRENT.md).

The frozen `realtext-long-v1` seed 20261205 code corpus extends the pinned
092453d source with distinct additional files. It preserves the original first
262016 IDs and 128 ending IDs; no entire-prefix repetition fills 500K/1M.
Each mode receives identical pretokenized arrays at the completions endpoint,
not chat text requiring tokenization. Temperature=0, thinking=false, DSpark=true,
one active request. Configured context=1046510 and stream capacity=8; this is
not an eight-request concurrency or multimodal performance qualification.

DMA-off contains the common batching/Engram/memory improvements but selects
legacy bulk transport and one producer region. DMA-on selects direct DMA-BUF,
a worker, two tickets, oldest-first progress and two producer regions. Both use
4 MiB chunks/window4/signal1/CPU7, event fences and busy producer polling. Native
arithmetic, precision, original Engram tables and feature settings are preserved.
The optional adaptive lower-CPU profile is not used in these throughput tables.

Large filesystem/I/O effects remain visible. For example, first 120K original
GPU activity was about 58%, versus 92% for DMA-off; physical reads differed
between ranks. At 250K similar byte totals did not imply equal exposed I/O
latency. The 250K DMA-on logs show 220618684928 payload bytes/rank, zero bulk staging-copy
bytes and 8 registrations, with 604M versus 420M producer-event queries. These
wait/finish counters overlap GPU dependencies and are not additive network-only
timings. This experiment does not provide an exclusive kernel/communication/
storage critical-path decomposition or establish the cause of each difference.

## Correctness, safety and reproducibility

Every generated token ID and the **full final-position FP32 vocabulary hash**
match across all six processes at each context. Cache counts, input hashes,
source/artifact/configuration identities and each recovery are verified. Native
7c retains its previous 147-step/810-test qualification; no native rebuild was
required. The long-context controls pass 56 unit tests, four standalone Engram
utility tests, mocked lifecycle checks, shell syntax and source-ledger verification.

120K/250K/500K used 20-minute windows (15 work + 5 recovery). The user explicitly
approved up to 40 minutes for each exact one-million-token trial (35 work +
5 recovery). The recorded approval expires after 24 hours; the default cap stays
20 minutes. Independent watchdogs, full-duration resource sampling, an 8 GiB
MemAvailable floor on both hosts and at least 62 seconds healthy production
between windows remained active. No candidate was permanently activated, and
no model/table/cache, kernel/network/firmware/package or clock setting changed.

Minimum full-window sampled MemAvailable: **12.120 GiB**. Timed-prefill
resource summaries with RDMA error deltas: **0 of 48**. Full-window CQ/flush
increments and OS-global swap (11346 pages in, 25297 out) are retained
in the validation evidence; do not call all lifecycle counters zero or attribute
all swap to inference. Samples are one second apart and cross-host timing is
approximate.

[Final raw snapshot](performance/snapshots/original19e-to7c-long-20261206-final/comparison.json) contains all 24 requests, exact inputs,
full resource samples, vocabulary records, restart receipts, actual extended-window
authorization, plans and log digests, with a SHA256 manifest. Its copied files
reproduce the comparison without live requests. Earlier 120K/250K/500K and first
million-token snapshots remain unchanged.

[Validation](performance/validation/long-comparison-20261206/README.md) records
cross-process equality, resource/counter observations, visible kernel review,
control checks and offline snapshot replay. `long_production_suite.py` prints a
plan by default; `--run` starts work under its authorization/window checks.
The immutable benchmark controller used b17ba63. `long_production_results.py
--freeze NEW_DIRECTORY` archives completed evidence; protocol comparison rejects
mixing these first-after-start observations with warmup-based measurements.

After final commit and SCP source synchronization, the read-only delivery audit
verifies matching clean `jmejiaperez` trees, 178 candidate native files, the source
archive, both mode configurations, all 225 original native files/configuration,
and the actual recovered service. Its delivered-HEAD receipt stays outside Git:
`~/tfp/prefill-optimization/results/long-production-final-audit-20261206.json`.
Use the [repository controller](PERFORMANCE-REGRESSIONS.md) for explicit mode
selection; copying source and preparing configs do not activate a candidate.
