# Remaining DMA-BUF research questions

These are follow-up candidates, not implemented or measured speedups. Current
producer overlap and CPU qualification are described in
[DMA-GAIN-IMPLEMENTATION.md](DMA-GAIN-IMPLEMENTATION.md).

## CQ progress when partial producers leave no work on the NIC

The worker keeps polling an active partial ticket even when no new network chunk
is GPU-ready. A future policy could distinguish outstanding NIC work from a ticket
waiting for its next GPU region, then compare bounded producer sleeps or CQ event
notifications. It must retain one CQ owner, progress/error deadlines and the
small-chunk busy-poll policy. Qualification must use producer2 directly; the
producer1 CPU saving cannot be assumed to compose.

The upstream [CQ notification API](https://man7.org/linux/man-pages/man3/ibv_req_notify_cq.3.html)
is one-shot. The [CQ event API](https://man7.org/linux/man-pages/man3/ibv_get_cq_event.3.html)
requires acknowledgement, and its example arms before draining to avoid missed
wakeups. Those APIs specify a correct protocol, not a latency advantage. CQ
channel creation, blocking, error handling and shutdown would need separate
pattern/fault and shared-latency tests. Retrieved2026-12-06; manual date2006-10-31,
upstream snapshot2026-08-04.

## PCIe relaxed ordering requires mechanism-specific capability proof

StrixFold currently registers bulk DMA-BUF regions in `rdma_bulk.zig:314` with
local-write and remote-write access, without the relaxed-ordering access flag.
Andromeda's installed `verbs.h:624` exposes the optional flag; lines2626–2633
explain that the ordinary MR wrapper may mask optional flags on an older kernel.
Consequently a successful call using a flag, by itself, is insufficient evidence
that a particular mechanism is active.

The upstream [MR API](https://man7.org/linux/man-pages/man3/ibv_reg_mr.3.html)
permits that flag for DMA-BUF registration. It changes write-after-write ordering
while preserving completion-based visibility. This is a contract to audit against
ticket reuse and READY/data/DONE operations, not a reason to remove GPU system
release or consumer fences. Retrieved2026-12-06; upstream snapshot2026-08-04.

NVIDIA's [24.07 feature history](https://networking-docs.nvidia.com/mlnxofedswum/24070610/changes-and-new-features-history)
describes generic PCIe relaxed ordering for ConnectX-4 and later, with firmware/
CPU conditions. Its older RSYNC entry also includes ConnectX-4. The separate
[DOCA3.6 PeerDirect page](https://networking-docs.nvidia.com/doca/archive/3-6-0/nvidia-peerdirect)
(last updated2026-11-16, retrieved2026-12-06) lists RSYNC for ConnectX-5 and later.
These are different generations and mechanisms of documentation; neither proves
support for this APU's DMA-BUF import path. Generic PCIe support, a PeerDirect
RSYNC callback and the actual verbs MR policy must be distinguished.

An unprivileged `lspci -vv` recheck confirms MT27700/mlx5_core, but capability
register details are access-denied. No setpci write, firmware/module change,
registration-policy change or relaxed-ordering benchmark was performed. Existing
known-pattern model/transport qualification remains for the tested strict policy.

## Priority

Current32K/65K samples show about95% GPU activity and12.7–13Gb/s verbs traffic per
direction, below the measured symmetric link bandwidth. Those are overlapping
observations, not pure compute/communication critical-path partitions. Changing
MR policy solely to raise isolated bandwidth has lower priority than proving a
remaining exposed wait. Selective signaling4/8 and constant-flight geometry
changes already failed to improve their measured controls; do not repeat them
without a new bottleneck hypothesis. Larger end-to-end gains will also require
expert/dense/index GPU work and workload-dependent original-table I/O research.

## Replicated index-query rows: a higher-value long-context candidate

Source evidence is more specific than a generic request for greater GPU
utilization. `weights.zig:525–537` loads index-query and index-head-weight matrices
without tensor sharding. `prompt.zig:1065–1138`, `indexer`, computes the complete
query rows, scores and top-k output on both ranks. `tri_index.zig:68–79` dispatches
the same 32-head/128-dimension FP4-key score operation. Normal attention heads and
MoE intermediate dimensions are already tensor-sharded; this index-query work
has a separate replication opportunity.

A candidate would partition complete query rows between the two GPUs, retain each
row's original head/dimension arithmetic and integer tie ordering, then all-gather
its final int64 selected indices before attention. The current model's top-k is
**512**, not 2048 (`config.zig:266`). At that width, half the rows sent by each rank
cost 2048 bytes per input query per indexed layer, before protocol overhead. For
L fully processed indexed layers at 2000tokens/s, the incremental ideal payload
is 0.032768×L Gb/s per direction. Actual replay and indexed-layer counts must come
from the workload; multiplying every layer by the whole prompt is incorrect.
This is a communication-volume calculation, not a demonstrated throughput gain.

The existing older near-limit trace attributed 205.726s of 798.326s to index and
selection. Halving *all* of that category with every other duration unchanged
would conditionally save 102.863s before new communication/synchronization costs;
it still would not reach 2000tokens/s. The latest 7c build has no new near-limit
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
- Direct-path selection: for a 2,048-row query block, each rank's 1,024-row
  contribution at k=512 is 4MiB, within the existing 4.25MiB legacy slot. Merely adding an all-gather does not prove it
  uses the DMA-BUF bulk path; verify the actual route and copy counts.

Before any speed claim, compare every intermediate selected int64 index against
the original full-row path using known/random/tied/causal/boundary inputs, then
full final-position logits/generated IDs and mixed/cache/vision behavior. Measure
where saved scoring exceeds the additional gather and changed ZIP dependencies.
This candidate is **not implemented, built, benchmarked or enabled** in the
current delivery; it requires a separate incremental native experiment. It does
not require changing model precision or inventing the missing split-K oracle.
