# DMA-on critical-path results — December 5–6, 2026

The gated experiments were implemented and tested. None qualified as an additional production optimization. The 2,000 uncached tokens/s target remains unmet.

Production is restored to the user-selected DMA-on build, `6f2c542741dcece533ce66b08d412b7ed240436d`. The final `zig/` tree, including HIP kernels, exactly matches both `092453d` and `6f2c542`. Rejected native changes were reverted in `47e6387`. Their source remains on `perf/dma-on-candidates-20261205`; immutable tested bundles and raw results are preserved. Startup scripts and defaults are unchanged.

## Fresh baseline

Three measurements per cell on frozen code/docs inputs, seed 20261205. Prompt RAM/disk caches disabled; filesystem caches left intact. DSpark, eight streams, full context and vision retained. These use raw token IDs and engine prefill timers, with a 64-output-token budget. They exclude text tokenization. The first 4K warmup is separate; slower first-look measurements remain in the results.

| Corpus | Tokens | Median uncached tokens/s | Median TTFT |
|---|---:|---:|---:|
| Code |32,768|1,790.07|18.3099 s|
| Docs |32,768|1,759.41|18.6288 s|
| Code |65,536|1,735.36|37.7726 s|
| Docs |65,536|1,724.36|38.0137 s|

Run: `dma-20261205T210007Z-realtext-baseline`. Summary: `results/dma-realtext-baseline-summary.json` in the investigation workspace.

## Implementations and decisions

| Candidate | Validation | Measured result | Decision |
|---|---|---|---|
| Defer the first shared-lane draft | Native build/tests, 19 API checks, 32 balanced 512-token pairs with background decode; exact tokens | TTFT median 0.784831 → 0.787663 s; p95 0.844081 → 0.871634 s | Rejected; fails 5% p95 gate |
| Delegate four original Engram heads to Vivian | Host RC patterns and faults; original raw bytes, tokens and full FP32 logits checked | 32K: 1,774.80 → 1,773.27 t/s; 65K: 1,748.56 → 1,747.77 | Rejected; neutral on this repeated-prefix class |
| Announce receive readiness before the local producer finishes | 551 native tests, delayed-TX transport test, GPU patterns, exact tokens/full logits at 512–65K, 19 API checks | 32K: 1,770.43 → 1,758.65 t/s; TTFT 18.51324 → 18.63639 s. 65K: 1,743.44 → 1,743.71; TTFT 37.59757 → 37.59215 s | Rejected; fails 2% throughput gate |
| Rename GU64k6 registers to avoid WMMA bank conflicts | Exact assembly roundtrip, ABI/metadata checks, ten boundary cases per GPU with exact outputs and intact guards | About 1.0–1.1% kernel time saved at 32/64 live rows; negligible at 16/48 | Rejected; fails 5% isolated real-kernel gate |
| Delegate eight original Engram heads | Raw-byte/token/full-logit qualification at 512/4K/16K; all six 93K token outputs and full FP32 hashes agree | 93K median: 1,797.06 → 1,737.73 t/s; TTFT 51.9493 → 53.7211 s | Rejected; 3.30% throughput regression |

The lookup prototype preserved original FP8 rows/scales and the existing BF16 decoding/projection order. Its separate host-memory RC channel stayed below 81 MiB per rank. The receive-fence prototype kept local sends behind the original system-release producer event. Neither changed precision, model files, context capacity or API behavior. Both are absent from final native source.

## What the profile establishes

Run `dma-20261205T215151Z-realtext-timeline-v3` includes both GPUs, memory copies, binary host events, Engram CPU intervals, clock calibration and resource sampling.

| 65K request | Engine prefill | Rank 0 GPU/copy union | Rank 1 GPU/copy union | Rank 0 idle overlapping rank 1 Engram join |
|---|---:|---:|---:|---:|
| Code |38.9784 s|34.9401 s|35.1261 s|1.6376 s|
| Docs |38.3658 s|35.4622 s|35.3430 s|0.8507 s|

These intervals overlap and must not be added as exclusive phases. Kernel time includes memory/dependency stalls. In the code trace, expert gate/up accounts for an 11.07 s union, down 5.38 s, expert preparation/combine 2.52 s and dense GEMM 7.21 s. Those categories can also overlap.

Each 65K prompt used 1,408 large direct gathers per rank, with 57.85 GB of own logical payload and **zero TCP fallback events**. Baseline TX/RX averaged about 11.86 Gb/s in each direction, with no new sampled retry/error deltas. At 2,000 t/s the measured logical volume would require about 14.1 Gb/s per direction, below the historical bidirectional measurement. This does not prove communication is fully hidden or establish a hardware throughput ceiling.

An early assessment incorrectly treated roughly 0.25 s of own-producer-wait/GPU-idle overlap as a complete bound on early-RX benefit. Matched cross-rank producer-readiness skew spans a 5.06 s union for code and 3.94 s for docs. That justified the implementation, but its throughput screen failed. Skew is not removable time.

## Filesystem warming and work distribution

The six public 93,335-token requests used modes `0,1,1,0,0,1` in the same processes:

- Delegation off: 1,494.60 / 1,797.06 / 1,816.85 t/s.
- Delegation on: 1,745.81 / 1,735.46 / 1,737.73 t/s.

The first pair appears 16.8% faster, but filesystem warming confounds it. The median regresses. Interior sampled physical reads on Andromeda fell from 10.81 GB in the first off request to 2.13 GB and 0.02 GB in later off requests; Vivian fell from 7.05 GB to 2.14 GB and 0.18 GB. GPU busy rose from about 76% to 93–95%. Delegation moved roughly 10–12 GB of physical reads to Vivian on each on request. It moved work correctly but did not deliver a sustained gain.

The new CPU-only residency probe uses private `PROT_NONE` mappings and `mincore`, without reading table contents, populating pages or changing cache advice. Both hosts reported zero physical reads and about 9.8–10.5 ms for 512 sampled rows, including weights/scales and hashing. These samples occurred after recovery; they cannot explain the earlier in-request cache state. [Linux documents residency as a transient snapshot](https://man7.org/linux/man-pages/man2/mincore.2.html), so no adaptive engine policy was introduced from this evidence alone.

## Retained tooling and reproducibility

- `live_state.py` verifies real processes, config bytes, binaries, every kernel object, bulk flags, GPU locks and protected source/deployment state.
- `research_window.py` enforces 15 minutes of work plus five for recovery, an independent watchdog, at least 8 GiB available memory per rank and 60 seconds of ready service between windows.
- Frozen real-text fixtures, both-rank profiling, interval/skew analyzers, GPU pattern tests, numerical qualification, balanced timing controllers and resource reducers are retained.
- Fourteen Python recovery/integrity tests pass. Native builds ran only with the model unloaded on Andromeda; immutable artifacts were copied and hash-verified on Vivian.

Raw summaries include `dma-balanced-20261205T221039Z-summary.json`, `dma-helper-screen-20261205T225936Z-summary.json`, `dma-early-rx-20261205T232823Z-summary.json`, `dma-bank-20261205T234209Z-{andromeda,vivian}.json` and `dma-helper-screen-20261205T234803Z-summary.json`. Portable summaries accompany the repository copy of this report. Replay native experiments from their archived source/bundles; final source intentionally omits their runtime features.

The 24 early-RX and 12 public-helper request/host resource records contain no new RDMA error deltas. Minimum available memory was 12.50 and 11.76 GiB respectively. Small nonzero system swap deltas are retained, without attributing them to the engine. Full C8/vision/long-context retention testing was not claimed for rejected candidates. No 131K–1M acceptance runs were warranted.

## Research references and next gate

[ROCR 10.1](https://rocm.docs.amd.com/projects/ROCR-Runtime/en/docs-10.1.0/api-reference/api.html) distinguishes exportable GPU allocations from guaranteed coherence. Buffer lifetime, producer completion and receive reuse still require explicit synchronization.

[LLVM issue 204254](https://github.com/llvm/llvm-project/issues/204254), opened June 16, 2026, motivated the register-bank experiment. [AMD documents gfx1151 wave32 WMMA](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/rdna/rdna3-dense-wmma-builtins.html). The dependent microprobe benefit did not translate into a sufficient real-kernel gain.

The closest public Spark source remains pinned at `74ac01362e96c1dc72df96737354ce408dceb272`. Its one-output-token text/API method differs from our raw-ID engine-timer runs; no hardware-only gap is claimed. [NVIDIA's networking guide](https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html) describes Spark's two independent PCIe Gen 5 x4 links; advertised port speed is not an inference throughput measurement.

Further lookup work needs matched, distinct first-look prompts and cache pressure, then a joint model of both ranks' residency, measured lookup service and exposed GPU idle. Any adaptive policy must avoid the demonstrated warm regression. Further GPU work should target actual expert/dense instruction, memory and dependency costs. Occupancy changes, fixed delegation and bank renaming have already failed their time gates. Storage replacement and asynchronous Engram I/O remain deferred.

## Archived source references

Inspect with `git show COMMIT:PATH`; these candidates are intentionally absent from final native source.

| Commit | File and function | Lines |
|---|---|---:|
|`d69200a`|`zig/src/families/dsv41/engram_helper.zig`, `Helper.begin/read/finish/close`|90–181|
|`d69200a`|`zig/src/families/dsv41/host_rdma_channel.zig`, `ActualChannel.open/transmit/close`|37–137|
|`d69200a`|`zig/src/families/dsv41/prompt.zig`, `engramAhead1`|1386–1417|
|`d85fc15`|`zig/src/families/dsv41/rdma_bulk.zig`, `prepareReceive/submit`|252–302|
|`d85fc15`|`zig/src/families/dsv41/rdma_bulk_worker.zig`, `runQueue`|5–113|
|`d85fc15`|`zig/src/families/dsv41/rdma_bulk_queue.zig`, `progress`|162–212|
|`d85fc15`|`zig/src/families/dsv41/model.zig`, `fillSplit` and fence placements|1163–1291|

## Final service state and inspection incident

Final verification passed for active `6f2c542`, config SHA `385c081a48182bd5862c2a9bbeccfe67b58b3dc363e785e414e3ffeb687cc007`, usable context 1,046,510, eight streams and no private port 8181 listener. Original checkout changes, production config and deployment links remain preserved. No experimental promotion, cache deletion, package/kernel/network change or push attempt occurred.

Earlier, an `llvm-objcopy` inspection command unintentionally rewrote 13 local baseline ELF containers. Exact originals were restored from verified Vivian copies; all 172 object hashes and service identity were checked. No model, Engram or cache data changed. `PROGRESS.md` preserves the incident and recovery receipts. Subsequent ELF inspection uses read-only parsers/readelf and separate generated outputs.
