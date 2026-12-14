## Current verified DMA-BUF delivery — 2026-12-06T09:14:39.227168+00:00

Matching clean `jmejiaperez` development checkouts on both machines: `94a86775ed39907d2a0927045ffc87ccb7fdfdc6` at `~/tfp/prefill-optimization/worktree`. Original checkouts and local files remain intact. The tested native/source bundle on both hosts is 7c845b7; production is restored to the captured 6f DMA-on configuration. New opt-in configuration files were prepared separately; no candidate was activated.

- 32,768 tokens: 1782.65→1798.16 uncached tokens/s; TTFT 18.3857→18.2271s. Mean window gain +0.737%, stage-adjusted interval [+0.514,+0.961]%; 12 pairs/4 independent ABBA windows.
- 65,536 tokens: 1763.86→1778.75 uncached tokens/s; TTFT 37.1623→36.8513s. Mean window gain +0.861%, stage-adjusted interval [+0.709,+1.013]%; 12 pairs/4 independent ABBA windows.

The separate CPU profile uses one producer region, a 25us pause and a 2048-row threshold. It reduces process CPU/token about 25–32% at 32K/65K versus its matching-binary busy-poll control, with short shared p95/decode/mixed/C8/vision guards passing. No throughput or wall-power gain is claimed; these savings cannot be added to the two-region speed result. Engine timing records have 0 cached tokens; filesystem caches were not purged. Final-position full FP32 vocabulary and generated IDs match. 147 build steps, 810 native tests and 23 offline control/analysis tests pass. ZIP/private cache restart and numerical screens through 262K pass; the latest near-million throughput is unqualified. The 2000t/s goal and DGX Spark parity remain unmet.

The extra 131K Engram helper screen was neutral/slightly slower (1696.32→1693.87t/s), despite 435,994 original rows completed remotely; keep it disabled. Markers, GU layout, four producer regions and alternative geometries did not establish better engine performance. Split-K remains unqualified without the missing independent oracle; numerical budgets remain unchanged.

Final recovery/source/native/object/config audit: `dma-gain-final-audit-20261206T091401Z.json`. Details and portable hashed evidence: [measured delivery](../worktree/tools/dsv41-hip/DMA-GAIN-RESULTS.md), [enabling and rollback](../worktree/tools/dsv41-hip/DMA-PREFILL-PROFILES.md), [source synchronization](../worktree/tools/dsv41-hip/CODE-SYNC.md). Earlier dated sections below are historical.

Kernel review: andromeda 0 matching fault/error lines, vivian 0 matching fault/error lines. Raw review is retained in results/dma-gain-final-kernel-review.json.


---

> Current continuation, 2026-12-06 00:00 UTC: Implemented and rejected independent receive-reuse fences and exact original-row Engram RC delegation; source remains in archived candidate commits. Finalnative tree exactly matches092453d. New two-rank timeline analyzer uses unions and calibrated full-sequence matching. See [DMA-ON-IMPLEMENTATION.md](DMA-ON-IMPLEMENTATION.md). Earlier dated sections below remain historical.

# Prefill architecture (19e0e7d66b38)

Source ranges refer to the pinned original checkout, before optional diagnostics additions.

|Stage|Source and entry points|Behavior|
|---|---|---|
|HTTP|zig/src/server/openai.zig:45-240, post/run|Validates request, dispatches streaming/non-streaming chat/completions.|
|Prompt|zig/src/server/prompt.zig:19-90, renderIds/prepare|Normalizes template messages, tokenizes, expands image spans; completions can take exact token IDs.|
|Generation|zig/src/server/chat.zig:171-300, prepare/generate|Builds engine request, sinks streamed tokens, records per-request runtime and metrics.|
|Cache/admission|zig/src/core/lane_host.zig:184-240,416-640, submitFn/admitOne/admit/prefilled|Owns request queue, prefix state lookup, admission and prompt statistics.|
|Context/prefill|zig/src/families/dsv41/lanes.zig:883-970,1151-1210, prefillSlice/fillStart/fillChunks|Allocates slot/extent in shared pool, restores kept state, schedules chunks, saves cache boundaries, yields between slices.|
|Chunk|zig/src/families/dsv41/model.zig:940-1110, fillChunk/fillWhole|Up to 2048 rows; split into two 1024-row chunks when enabled and replay cut permits.|
|ZIP|zig/src/families/dsv41/model.zig:1117-1265, fillSplit|Queues alternating half computations and gather begin/end on one model stream; NIC proxy work overlaps other-half GPU work. First 20 target layers ingest full prompt; last 20 consume replay window.|
|Engram|zig/src/families/dsv41/prompt.zig:1290-1618, engramReadAhead/Rows/Gate/Xchg|Host read-ahead threads, pinned uploads, projections, two-stage column-half exchange, sum and gate. AIO off is distinct from existing read-ahead threads.|
|Attention/KV|zig/src/families/dsv41/prompt.zig:827-1107, attention/kvSourceUpdate/indexer|Query/KV projections, RoPE/compression, sparse selection, attention, output projection; updates shared persistent per-layer caches.|
|Experts|zig/src/families/dsv41/prompt.zig:1135-1185; exl3_experts.zig:133-252, pfPlan/promptPf|Routing, grouped expert jobs, EXL3 decode+WMMA gate/up/down, deterministic weighted combine. Jobs use 64/128-row shapes.|
|Dense projections|zig/src/families/dsv41/exl3_prefill.zig:110-145, matmul/gemmTile/gemm|Rotated inputs, fused quantized GEMM when supported; unpack+matmul fallback.|
|Collectives|zig/src/families/dsv41/coll.zig:90-190; rdma_proxy.zig:125-167|Transport-neutral begin/end; slot-fitting payloads use GPU stage/collect kernels, larger ones use tcp_coll.|
|NIC|zig/src/families/dsv41/rdma_core.zig:35-175; rdma_nic.zig:123-214|One RC WRITE WITH IMMEDIATE, local and peer completion, trailer verification, then release done. One exchange outstanding in core loop despite multiple reuse slots.|
|GPU copies/coherence|zig/kernels/hip/dsv41/coll.hip:50-145; gpu/hip/memory.zig:204-270|Pinned coherent mapped slab, GPU producer copies into TX, GPU consumer copies RX; system-scope flags and fences. In-place own-rank output skips a redundant own copy.|
|Fallback|zig/src/families/dsv41/tcp_coll.zig:240-355|DMA stages to pinned memory, exchange over Mellanox IP sockets, uploads peer result, copy-stream/event sequencing. No USB4 configured.|
|Logits/decode|zig/src/families/dsv41/prompt.zig:1717 onward; model.zig:1245-1265; lanes.zig fill completion|Head all-gather, token selection and transition to the shared lane decode loop/DSpark.|

## Measurement caveats

Existing model.ptimer changes split execution: model.zig:951 chooses fillSplit only with ptimer null. Do not use --profile 2 as ZIP baseline. Existing request runtime already returns prefill_seconds and token_sha; aggregate metrics validate single-request attribution. Timing event intervals contain execution and dependency waits, not pure kernel arithmetic. Host call timers measure submission/blocking, not GPU completion, unless sync mode alters execution.

Production FILL_SLICE_MS=1000 synchronizes the model stream at slice boundaries (lanes.zig around 1165). This can interrupt cross-chunk read-ahead/queueing and is a candidate only after profiling, with fairness measured separately.

The host's `lane_host.zig:568-571 sliceNs` bypasses slicing when no stream decodes and no cut-in is configured. Thus the idle single-request baseline does not pay the 1000 ms slice boundary; mixed prefill/decode does. Slice boundaries call joinAhead and stream synchronization before decode resumes. The compiled computation batch size, rather than an HTTP option, bounds the work between scheduler checks. `CHUNK_ROWS` values in a few early experimental configs were annotations only, not a supported runtime switch; model.chunk_rows and the startup handshake/report are authoritative. The experiment controller no longer emits that annotation.


## Experimental scratch lifetime audit

ZIP runs all GPU computation on Engine.s; overlap is with the NIC proxy/copy stream. The shared scratch candidate reuses expert temporary arrays, decode scratch, GEMM workspace, attention q/o/u, index score/keys/tmax and Engram gate's kv output between halves. Each producing/consuming operation is fully queued before the next half reuses it. Pending gather inputs/outputs (ga/gm/ekg), per-half hidden streams, indices carried across layers, Engram own projections and row inputs, and DSpark taps remain private. CPU Engram read-ahead does not write these GPU scratch areas. Prefill pause synchronizes before decode/cut-in scratch reuse. Sharing is activated only for HIP ZIP halves; standalone and CUDA chunk construction retains independent workspaces.

HIP TP2 pa/pm fallback partial allocations are unused because Engine.sendOf always chooses the own-rank portion of the gather output. CUDA/2D allocation is retained. Engram ek on HIP stores only a column-half projection; whole projections go straight into ekg. Unpack scratch is required when either fused GEMM row tile is absent; both tile entries must be present before omitting it. The matmul fallback itself is unchanged.

## Measured-path details and development changes

Original model.zig Model.init around564 creates64 buffered Engram reader threads per rank, plus the caller participates in Pool.work. This is already asynchronous read-ahead relative to GPU execution, distinct from ENGRAM_AIO=1. Hasher uses24 columns (8 heads×3 ngrams),12 per rank. Original tables are read-only and remain on internal NVMe. Routed MoE topk is6 plus the shared expert, not8; rank expert width is1152 of full2304, hidden5120,384 routed experts.

Development model.chunk_rows is4096 for HIP and2048 for CUDA; physical extent_rows remains2048 and growth32768. lanes.prefillChunkRows chooses2048 with another active stream,4096 solo, and caps work at a4096-token cache boundary before growth. Both ranks consume the transmitted actual chunk row count; identity/plan handshakes preserve agreement. See adaptive7eb9823 and gather-reuse eb06238.

Integrated7afc0f0 prompt.engramAhead1 calls Pool.gatherOrdered only for buffered prompt read-ahead. engram_io.zig Pool.gatherOrdered sorts an index permutation by table row ID, reads each unique row once via existing workers, then copies duplicate weight/scale bytes back to original requested positions. Small batches<128 use original gather; decode and AIO paths retain existing behavior. Allocations are two bounded indices per requested row, released after gather. No table data, hash, FP8 decode or GPU arithmetic changes. Optional TF_DS_PREFILL_IO_STATS CPU timestamps are parsed once at EngramHost.init, disabled by default, and do not add GPU synchronization.

The prepared32-row expert branch93c6f7f changes pfPlan/promptPf, hip_load.pfExperts, registry specs and exl3_pf.hip template specialization.64/128 indices remain0/1, new32 index2; partial/older kits fall back to64 before count/place using recomputed nmax/maxjobs. Only HIP job scratch grows to the32-row capacity. This experiment compiled and matched numerical checks, but both4K/2K batch policies regressed; it is rejected and excluded from9374911.

## Index scoring at long contexts (retained9374911)

prompt.zig:1042-1110 indexer produces query/head weights, bounds score workspace by rb, then scores the compressed KV prefix and selects top-k. tri_index.zig:68-79 takes the native aux.index_rows path only for FP4 caches with32 heads×128, no base and non-rowwise mode; other cases retain Triton. tri_aux.zig:157-163 indexGrid splits key tiles to target240 workgroups. aux_index.hip:101-260 decodes64 keys per tile exactly to BF16, shares them across8 query rows, holds query fragments in registers, and uses double-buffered LDS/WMMA with fixed FP32 reduction order. Causal visibility skips wholly invisible tiles. Large-context cost is not simply full dense attention: compression, per-layer sources and replay must be accounted for. The measured near-limit index+selection cost205.726s makes this a priority for future isolated, exact-output kernel experiments.


## Experimental first-layer prefetch,4e689da

`prompt.zig` EngramHost.ahead_first_only defaultsfalse and is parsed once from TF_DS_ENGRAM_PREFETCH_FIRST_ONLY. `engramReadAheadAll` can fetch only the next chunk's first layer; `Model.engramAheadNext` already schedules its second layer after first-layer consumption. This avoids joining both sequential layer reads at the first consumer without changing gather ordering, row data, buffer ownership or join/cancellation lifetimes. It is opt-in and not promoted. See READ-AHEAD-EXPERIMENT.md for the measured opportunity, regression test and active validation state.

## Continuation evidence, 2026-12-04 14:55 UTC

Exact index and model-resident Engram replay completed; see [INDEX-IO-MICROBENCHMARKS.md](INDEX-IO-MICROBENCHMARKS.md) and results/index-micro-summary.json. Index query streaming increased resident capacity but regressed measured kernel times; no new HIP index variant selected. A public93335 trace now quantifies storage-related idle; earlier statements that this trace remains future work are superseded. First-layer-only Engram same-binary tests showed no repeatable gain; keep defaultfalse, see [READ-AHEAD-EXPERIMENT.md](READ-AHEAD-EXPERIMENT.md). These experiments preserve numerical precision, original Engram and all production features.

Independent expert job partition4603a14 is undergoing native/host/runtime validation; it preserves64-row jobs while selecting32-row kernels only for existing jobs<=32. It is not the rejected forced32 policy. Read [EXPERT-HYBRID-EXPERIMENT.md](EXPERT-HYBRID-EXPERIMENT.md) and PROGRESS.md for current evidence/status. Original selected9374911 remains the review candidate; no promotion or2K claim.

## Collective memory path (existing implementation)

```mermaid
flowchart LR
 A[Own-rank GPU output] -->|HIP copy after producer event| T[Coherent host TX slab / reused MR]
 T -->|RC WRITE WITH IMMEDIATE| R[Peer coherent RX slab / reused MR]
 R -->|Completion / readiness then HIP copy| G[Peer GPU gather output]
 T -. Oversize payload / TCP fallback .-> R
```

The host slab is GPU mapped but the engine still copies to/from model buffers. Successful direct DMA-BUF microtests do not remove those engine copies. Model stream ordering, proxy completion and receiver reuse govern safety; physical unified DRAM alone is insufficient. The4.25MiB configured slot is smaller than many20/40MiB prefill gathers, which therefore use the existing TCP fallback. Larger-slot tests changed verbs utilization without a meaningful short-prefill gain.

Existing prompt.pfHistOn/pfHist (TF_DS_PF_HIST) already emits per-expert row counts after a stream synchronization and metadata copy. It is useful to reconstruct balanced job sizes in diagnostics; never enable it in acceptance timing. The hybrid diagnostic reuses it rather than adding another synchronizing path.

The16K histogram diagnostic verifies the existing replay shape: Model.fillSplit processes layers before the replay cut over the full prompt; replayCut narrows later layers to the required tail. This trace has40 layers withcut20: layers0–19 each seeeight2048-row chunks; layers20–39 each see128 tail rows. This is existing baseline/model behavior, not an optimization introduced here. Account for it when deriving FLOPs/communication; multiplying40 full layers by every prompt token overestimates actual executed work. Sources model.zig fillSplit/replayCut near1248–1268; prompt.zig pfHist.

## Final continuation status, 2026-12-04 15:25 UTC

Experimental policies remain outside selected9374911. Current tools-only4398815 preserves inference. Pinned source/function ranges and preserved patch packages are listed in the three experiment reports.

See [the completed review](INVESTIGATION-REVIEW.md) and `results/final-state-20261204T152543Z.json`. Earlier dated pending notes are historical.

## Next-plan evidence, 2026-12-04

Optional host observations now trace `RdmaProxy.gatherBegin/gatherEnd` (`rdma_proxy.zig:132–201`), proxy GPU-ready/post/completion observations (`rdma_core.zig:38–145`), and TCP event/exchange/upload boundaries (`tcp_coll.zig:180–343`, `tcp_wire.zig:246–262`). `Trace.init/recordAt/checkpoint/flush` live in `prefill_trace.zig:46–146`; the disabled path opens no file or buffer. Scheduler watermarks drain a bounded multiwriter ring. Rank1’s existing `_exit` workaround is preserved; private profiling uses explicit scoped finalization. See [pipeline diagnostics](PIPELINE-DIAGNOSTICS.md).


## 2026-12-04: opt-in bulk RDMA implementation

Large eager gathers can now select a separate RC bulk QP instead of the historical TCP fallback. Small-message RDMA remains unchanged. Default TF_COLL_BULK=legacy; opt-in rdma_dma uses pinned host DMA staging and rdma_dmabuf uses dedicated exported HIP communication allocations.

Source map (final runtime 2c39acb):

|File/function|Lines|Responsibility|
|---|---|---|
|zig/src/families/dsv41/rdma_proxy.zig gatherBegin/gatherEnd|162–239|Threshold route, selected-mode errors, unchanged small proxy|
|rdma_proxy.zig failBulk/releaseDevices|69–72,110–124|First-error consistency and teardown hook|
|rdma_bulk_core.zig Ready/validate|16–44|Epoch, sequence, site, size, geometry, rank and receive region metadata|
|rdma_bulk_core.zig Core.begin/progress/poll|73–195|Receive ownership, bounded chunk pipeline, CQ validation, future READY|
|rdma_nic.zig postWrites|248–258|Linked signaled WR list/one submission per window|
|rdma_bulk.zig registerDevice|147–165|HSA export, DMA-BUF MR cache and owned-allocation bounds|
|rdma_bulk.zig begin/end|213–315|Producer events, asynchronous staging and GPU/NIC progress|
|rdma_bulk.zig quiesce/close|322–367|QP stop, copy drain, MR/export release before owners free|
|prompt.zig Arena.takeComm|119–130|Dedicated communication owners in direct mode, legacy allocation otherwise|
|model.zig open/close|490,595–640|Lifetime hook on normal teardown and initialization error unwind|

See BULK-RDMA-IMPLEMENTATION.md and BULK-RDMA-RESULTS.md. Host trace intervals are nested observations; never add them to GPU kernel/copy durations as exclusive phases.

V4 Core.checkPeer (rdma_bulk_core.zig:135) bounds TCP health checks to 100us; Bulk.open disables SO_BUSY_POLL on that health-only socket. CQ/error/atomic-abort progress is not delayed by the health timer. Global network configuration and legacy sockets are unchanged.


## 2026-12-05 03:14 UTC: RDMA overlap continuation

Optional bulk worker/protocol2 supports two same-stream cross-disjoint ZIP gather tickets using existing communication owners, a shared write window and sticky asynchronous failure. System-release and receive-completion ordering remain explicit. Source map/ranges: RDMA-OVERLAP-IMPLEMENTATION.md.

## 2026-12-06 producer prefixes and bounded lookup leases

The new opt-in path retains model request scheduling and the same two ZIP communication buffers. In `worktrees/dmabuf-producer-tiles/zig/src/families/dsv41/prompt_tiles.zig`, `begin` (27–37) checks world2, shape and previous-ticket disjointness, then prepares an immutable full gather before GPU production. `attention` (44–57) keeps full attention input work and divides only final projection rows; `moe` (58–72) keeps full routing/GU/down and divides only final combine. `prompt.zig:856–862` exposes projection ranges; `prompt.zig:1226–1238` exposes the unchanged MoE prefix and row combine. Tiny/edit/2D cases keep their original path.

`rdma_bulk.zig:245–290` registers/reuses the original device spans and publishes a ticket. `rdma_bulk_tiles.zig:52–59` records the prior-consumer RX reuse event. `publish` (60–73) records a system-release producer event/optional marker before release-publishing its count. Worker `advance` (74–96) acquire-loads only published events and advances complete ready chunks; the last incomplete network chunk is unavailable until the last tile. `rdma_bulk_queue.zig` posts only `ready_chunks`, preserving one QP/CQ owner and global window across two slots. Consumers still wait for whole-gather completion. A region event does not authorize a read of unfinished bytes.

Coherent markers (`rdma_bulk_signal.zig:17–50`) preserve full64bit ticket generations in cache-line-separated mapped coherent words. Every marker follows the retained system-release event. CPU acquire reads gate NIC submission; at most1ms health queries propagate driver errors. Last producer streams are drained before marker free, otherwise allocation remains until process exit. Default remains events. These tests demonstrate this allocation/driver path on this hardware; they do not establish support for every HIP allocation class or a general GPUDirect API.

The optional CPU cadence control is parsed once at a prefill chunk boundary (`coll.zig:161–175`, `model.zig:fillChunk`); bounded values update an atomic worker cadence (`rdma_bulk.zig:208–216`). A missing control file environment variable preserves the static configuration. Producer backoff never replaces active CQ progress. Benchmark controls are private files, absent from production by default.

The independent Engram experiment uses `engram_leases.zig:21–83`: sorted unique tasks share atomic local/remote claims. Only unclaimed original four-gram tasks may be leased, at most64 and one outstanding lease. The worker uses the existing pool/read path. `engram_steal.zig:gather` (116–149) attaches a live job; detach publishes own completion immediately. `serve` (202–231) grants help only after local I/O finishes and local pool is idle; already granted bounded work may finish. `transfer` (232–287) validates full job identity, exact destination/ID list and payload SHA, then copies original FP8/scales to their original owner positions before marking complete. Qualification independently rereads owner bytes; normal performance mode omits that duplicate I/O.

The auxiliary RC payloads are registered host memory and use a separate QP. They are not GPU zero-copy payloads. GPU bulk stays DMA-BUF with zero staged payload bytes. No weights, quantization, Engram table contents, KV layout, context capacity or stream count change. The8/16 auxiliary pool setting counts worker threads; the calling service thread also participates in pool reads, as in the original pool.


## 2026-12-06 exact-output producer regions

New `prompt_tiles.zig` divides only the final attention projection and MoE combine into bounded row regions, reusing the two ZIP buffers/tickets. `rdma_bulk_tiles.zig` separately publishes RX reuse and TX prefix readiness; the worker posts only wholly GPU-ready network chunks and consumers wait for all receive completions. Fixed routing/GU/down/FP32 combine order and existing fences remain. `Model.fillChunk` optionally applies producer-only25us cadence at>=2048rows; smaller chunks busy-poll and active CQ progress keeps polling. Profiles remain separate: tiles2/poll0 for overlap versus tiles1/poll25/min2048 for CPU. Default tiles1/poll0/min0 unchanged. New generation events add no payload allocation.


## 2026-12-06 replicated index-row follow-up


Source evidence is more specific than a generic request for greater GPU
utilization. `weights.zig:525–537` loads index-query and index-head-weight matrices
without tensor sharding. `prompt.zig:1065–1138`, `indexer`, computes the complete
query rows, scores and top-k output on both ranks. `tri_index.zig:68–79` dispatches
the same32-head/128-dimension FP4-key score operation. Normal attention heads and
MoE intermediate dimensions are already tensor-sharded; this index-query work
has a separate replication opportunity.

A candidate would partition complete query rows between the two GPUs, retain each
row's original head/dimension arithmetic and integer tie ordering, then all-gather
its final int64 selected indices before attention. The current model's top-k is
**512**, not2048 (`config.zig:266`). At that width, half the rows sent by each rank
cost2048 bytes per input query per indexed layer, before protocol overhead. For
L fully processed indexed layers at2000tokens/s, the incremental ideal payload
is0.032768×L Gb/s per direction. Actual replay and indexed-layer counts must come
from the workload; multiplying every layer by the whole prompt is incorrect.
This is a communication-volume calculation, not a demonstrated throughput gain.

The existing older near-limit trace attributed205.726s of798.326s to index and
selection. Halving *all* of that category with every other duration unchanged
would conditionally save102.863s before new communication/synchronization costs;
it still would not reach2000tokens/s. The latest7c build has no new near-limit
trace, and a first implementation would cover only eligible rows/layers. Do not
apply that older bound as an actual speed forecast.

Required engineering work includes:

- Correct views of query latents, hidden inputs, global positions, visibility,
  compact top-k output strides and shared scratch; preserve causal/padded rows.
- Candidate-pool and replay-cut ownership. A bounded first experiment could cover
  indexed layers before the candidate source and retain the existing path for
  short/replay-tail rows; later pool masks must remain complete where required.
- Ticket capacity. `prompt_tiles.attention` currently prepares an attention ticket
  **before** `attentionPrepare` invokes the indexer. A preceding ZIP gather can
  already own the other ticket. Adding a blocking index all-gather at that point
  can require a third ticket or deadlock. Refactor preparation or drain a proven
  dependency while measuring the overlap cost; do not silently enlarge the queue.
- A distinct checked collective site, matching peer configuration, full sequence/
  epoch validation, registered cidx-buffer lifetime and whole-gather consumer wait.
  The collective API already supports int64 raw-byte all-gather (`coll.zig:22–42`).
- Direct-path selection: a half2048-row query block's512 indices is4MiB, within
  the existing4.25MiB legacy slot. Merely adding an all-gather does not prove it
  uses the DMA-BUF bulk path; verify the actual route and copy counts.

Before any speed claim, compare every intermediate selected int64 index against
the original full-row path using known/random/tied/causal/boundary inputs, then
full final-position logits/generated IDs and mixed/cache/vision behavior. Measure
where saved scoring exceeds the additional gather and changed ZIP dependencies.
This candidate is **not implemented, built, benchmarked or enabled** in the
current delivery; it requires a separate incremental native experiment. It does
not require changing model precision or inventing the missing split-K oracle.
