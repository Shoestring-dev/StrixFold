# DMA-BUF producer overlap and CPU cadence

This development work builds on the already enabled direct DMA-BUF transport in
`rdma-overlap-cadence`, native commit `6f2c542741dcece533ce66b08d412b7ed240436d`.
It does not repeat or add the earlier TCP-to-DMA throughput improvement. The
running service returns to that captured configuration after every trial.

## Implemented behavior

`TF_COLL_BULK_PRODUCER_TILES=2` divides the final attention projection and MoE
combine into two row regions. The communication worker starts complete network
chunks from the first finished region while the GPU computes the next region.
Only those last producer operations are divided; routing, expert gate/up/down,
quantization and FP32 expert accumulation order retain their original behavior.

- `zig/src/families/dsv41/prompt_tiles.zig:27–72`, `begin`, `attention`, `moe`,
  prepares the existing gather and publishes row regions. Minimum 256 rows per
  region, at most 4 regions; unsupported edits/2D/shapes retain the existing path.
- `zig/src/families/dsv41/rdma_bulk_tiles.zig:6–90`, `rowEnds`, `readyChunks`,
  `Tiles.prepare/publish/advance`, separates RX-buffer reuse from TX-producer
  readiness. Only complete ready network chunks post; the last partial chunk
  waits for the final producer. CPU release/acquire publishes region metadata,
  and HIP system-release events establish GPU readiness.
- `zig/src/families/dsv41/rdma_bulk_worker.zig:5–100`, `runQueue`, advances the
  existing bounded two-ticket queue with one CQ owner. Consumers still wait for
  the complete gather. No additional payload buffer is allocated. Ticket/site/
  epoch and full 64-bit sequence validation remain in force.
- `zig/src/families/dsv41/model.zig:961–970`, `fillChunk`, and
  `rdma_proxy.zig:67–75`, `setProducerPoll`, apply the separate optional cadence.
  `rdma_bulk_settings.zig:43–45`, `Settings.pollForRows`, keeps chunks below the
  configured threshold busy-polling. Larger chunks may sleep while waiting for
  a producer; active CQ progress continues polling.

Both mechanisms are optional. Defaults remain 1 producer region, 0 microsecond
pause and 0 threshold. Transport memory registration and RC WRITE completion
protocol are unchanged. These changes do not alter kernel parameters, NIC
configuration, precision, model files, original Engram tables, context capacity,
stream count or the OpenAI API/custom metadata.

## Separate profiles

Both use `TF_COLL_BULK=rdma_dmabuf`, `PROGRESS=worker`, `INFLIGHT=2`,
`SCHED=oldest_first`, `CHUNK_MIB=4`, `WINDOW=4`, `SIGNAL_EVERY=1`, `CPU=7`.
Names other than the first are prefixed with `TF_COLL_BULK_`.

| Profile | PRODUCER_TILES | PRODUCER_POLL_US | PRODUCER_POLL_MIN_ROWS | Purpose |
|---|---:|---:|---:|---|
| Existing DMA-on |1|0|0|Captured running6f baseline|
| Speed candidate |2|0|0|Earlier transfer of GPU-ready regions|
| Qualified CPU profile |1|25|2048|Lower process CPU/token while preserving latency guards|

`PRODUCER_FENCE=event` remains selected for both new profiles. Do not combine the
CPU saving with the speed estimate: partial-ticket CQ polling changes the worker
behavior. Neither a lower CPU count nor the isolated kernel result proves higher
engine throughput or lower wall power.

The immutable tested build is `deploy/dma-adaptive-cadence-v1`, source commit
`7c845b73210d63aa71094fb6385dc3afce703ac8`. Later commits change investigation
controllers/documentation only. Both hosts have identical hashed native files,
GPU objects and this committed source snapshot. Andromeda built it offline;
Vivian was not rebuilt. Original checkouts and their local changes are preserved.

## Evidence and limits

The two-region crossover improves uncached engine throughput about 0.8–1.1% at
4K–65K, with exact generated-token hashes and full FP32 vocabulary hashes at prompt completion. An independent
reverse window reproduces a positive effect at every tested size. The fixed
public-configuration6f-versus-new-build comparison uses independent ABBA restarts;
its final run-cluster confidence expansion is recorded separately. Do not use
within-process repeats as independent confidence clusters.

The CPU profile passes short shared p95 TTFT (512 ratio 1.012142,4K 1.000045), solo
decode ratio 0.995243, mixed maximum-gap ratio 1.007084, C8 and vision. Six4K/32K
pairs and an independent reverse65K window show about 25–32% lower process CPU
per token at 32K/65K, with no demonstrated throughput change. This comparison uses
its own matching-binary busy-poll control, not old 6f production CPU measurements.

147 build steps and 810 tests passed. GPU-produced known patterns on both ranks,
odd lengths, delayed producers, ticket wrap and actual partial-publication
failures passed. Selected two-region model checks include shared decode, eight
streams, vision, tool/reasoning/DSpark/API cases, ZIP boundaries and private
persistent-cache restart. Exact full-logit/token screens extend through 262K.
The latest profile has no new near-million-token throughput qualification;
capacity remains unchanged. All cold-prefill timing records have0 engine cached
tokens; filesystem caches were not purged.131K single-pair gains are confounded
by lookup warming and cannot be attributed to producer tiling.

The 2000 uncached t/s target and dual DGX Spark parity remain unachieved. Kernel
execution still occupies most of the traced65K interval; long-context index and
expert/dense compute, plus input-dependent lookup I/O, remain relevant. Host
collective call durations include GPU/peer waits and cannot be counted as wire
transfer time or added to overlapping kernel/I/O durations.

## Experiments not selected

- Four regions did not establish a meaningful advantage over two;4K outlier is
  retained.2MiB/window8 and8MiB/window2 did not improve the selected4MiB/window4.
- Coherent `host_signal` producer markers retained events and passed correctness
  gates, but showed no end-to-end speed gain; event remains selected.
- Static10/25us cadence failed512-token p95 guards. The qualified CPU policy
  filters small chunks; it is not approval of the original static pause.
- A checked register-bank rename improves an isolated GU kernel about1.1%, but
  its engine screen did not establish a gain. It is an optional archived bundle,
  not the selected build's kernel.
- Bounded original four-gram leases preserve table bytes and pass numerical
  qualification, but repeated32K/65K and first-look16K screens do not establish a
  speed gain. Their native source is isolated on `perf/dmabuf-engram-steal`.
- Split-K arithmetic changes remain unqualified: the independent1067cf0 oracle
  is absent on both machines and the user knows of no backup. Frozen numerical
  budgets are retained. Matching current source does not replace that oracle.

## Reproduction and recovery

`static_gain_trial.py` compares public static settings against captured 6f using
four ABBA processes, one retained warmup/process, exact tokens/full logits and
separate functional checks. `static_gain_suite.py` predeclares 12 then24 matched
observations, one independent window as one confidence cluster, and stage-
adjusted intervals. A failure stops the suite. All live controllers use approved
15 minute work plus5 minute recovery watchdog windows and at least62 seconds
verified healthy production between windows, with 8 GiB MemAvailable per rank.
No automatic promotion is performed.

Raw JSON, request resource samples, failed receipts, qualification composites and
all14 investigation reports remain under `~/tfp/prefill-optimization`. See
`reports/DMA-GAIN-RESULTS.md` and the portable evidence delivered alongside this
file for final numerical results. Enabling instructions are in
[DMA-PREFILL-PROFILES.md](DMA-PREFILL-PROFILES.md).
