# Index-row split: conditional break-even model

Prepared 2026-12-11 UTC from source inspection and historical local measurements.
**These estimates are not measurements of candidate 01cbd3e6 and do not establish
a TTFT or throughput improvement.** The current approved four-window pilot at
4K/32K/131K is unchanged. Context expansion is future qualification work.

## Scope of the experiment

The current model has 40 layers and query-index sources at
2,8,14,20,24,28,32,36. Candidate source and encoder/decoder cut are layer20.
Before that cut, layers2/8/14 use compression ratio2 and process the full cold
prompt. Layers at/after20 see only the bounded replay/decoder rows, although
their compressed-key prefixes can be longer. Candidate-pool selection and its
cross-layer state are intentionally outside this first split experiment.

Relevant current source:

- `zig/src/families/dsv41/prompt.zig`, `indexRowPlan` and `indexer`:
  at least256 query rows and32768 compressed keys; query layers before candidate
  source; native32-head/128-dimension kernel; no image spans/BF16 wire/edit path.
- `prompt.zig`, `indexSelectRows`: original whole-query projection, RoPE,
  quantize/dequantize and weight projection remain replicated. Only independent
  score/top-k rows split. Row workspace is bounded by `rb * n_comp`.
- `model.zig`, `fillWhole` and `fillSplit`: cut at `c.layers/2`, then
  `prompt.replayCut` keeps only positions at or past the request's replay cut.
- `prompt_tiles.zig`, `attention`, and `prefill_index_rows.zig`, `exchange`:
  local score work precedes draining the previous ZIP ticket; the new index
  ticket finishes before an attention-producer ticket is reserved.

Do not multiply all eight index layers by every prompt token when estimating
this experiment. Do not add both GPUs' simultaneous computation times to wall
time. The relevant delay is the slower rank's critical path.

## Historical measurements used

The standalone **2026-12-04** reference index kernel was object
`242aae02ff419a0c32afba25cdf59804513a89f5c1fb560a0fd8b353c3e0d2c6`,
256threads,8rows/workgroup. It ran without the resident model. At target240,
five event-timed samples per shape gave:

| Query rows | Compressed keys | Median score/keys/tile-max time |
|---:|---:|---:|
|512|8192|0.938223ms|
|256|32768|1.886700ms|
|128|131072|3.507581ms|
|64|262144|3.461049ms|
|32|524224|3.461222ms|

Raw source:
`results/micro-20261204T134339Z-index.jsonl`. The comparable reference runs
`micro-20261204T135023Z-index.jsonl` and
`micro-20261204T135516Z-index.jsonl` gave about1.89ms at256x32768 and
3.50–3.52ms at128x131072. These are score-kernel timings, not whole indexer,
top-k selection, collective, model or new-candidate timings. Different input
seeds/contexts, GPU clock/power state and resident memory can change the cost.

The **2026-12-05** two-rank bulk microbenchmark used native6f2c542,
DMA-BUF/worker/inflight2/oldest_first/chunk4MiB/window4/signal_every1,
20 measured samples after warmups. Median consumer-complete times:

| Bytes per rank | Rank0 | Rank1 | Rank0 payload rate per direction |
|---:|---:|---:|---:|
|4,456,385|2.001363ms|1.996192ms|2.227GB/s|
|12MiB|4.792550ms|4.787735ms|2.626GB/s|
|40MiB|15.879384ms|15.873490ms|2.641GB/s|
|80MiB|31.668767ms|31.666222ms|2.649GB/s|

Raw sources:
`results/dma-20261205T214634Z-realtext-timeline-v2-bulk-micro-rank0.samples.jsonl`
and corresponding `rank1.samples.jsonl`.

An important boundary: the old harness's4MiB cases fit the legacy4.25MiB slot
and are **not direct evidence for a4MiB DMA-BUF gather**. The candidate explicitly
forces `prompt_index` through DMA-BUF. The smallest measured old direct gather
above the slot boundary is4,456,385bytes. The table therefore supports an
approximate payload scale, not an exact new4MiB latency claim.

The older near-limit profile at1,046,446 input tokens, retained9374911, reported
196.746673s of rank0 index scoring,205.726202s including selection,753.237614s
kernel union and798.326017s request prefill. Source summary:
`reports/BOTTLENECKS.md`, near-limit attribution. This older instrumented run is
not the current7c baseline and not candidate01cb. Halving its entire205.7s index
category would be an overestimate for this bounded first implementation.

## Transfer volume and break-even

For `R` query rows and top-k512, each rank sends:

`ceil(R/2) * 512 * 8` bytes.

At2048rows this is4MiB per indexed site, or12MiB per rank across the three
eligible layers. Per fully eligible input token, the incremental payload is
6144bytes/rank. At2000tokens/s that would be98.304Mbit/s per direction for
these three layers, before protocol overhead. This is a volume calculation,
not proof that a small-message dependency is free.

With the historical42Gbit/s aggregate bidirectional ceiling, simultaneous4MiB
exchange has a payload floor of about1.598ms. Historical larger collectives
achieved about21Gbit/s/direction. A1.6–2.0ms transfer scale is plausible for a new
4MiB exchange, before newly exposed dependency, host/fence and progress overhead;
it has not been measured for this candidate.

Historical index points imply roughly0.21–0.225ns per query/key pair. With
2048rows, rough full-score and half-score costs are:

| Compressed prefix | Full score work | Half score work | Gross score saving |
|---:|---:|---:|---:|
|32768keys|14.1–15.1ms|7.0–7.5ms|7.0–7.5ms|
|65536keys|about28ms|about14ms|about14ms|

Both numbers are extrapolations across kernel shapes. Top-k savings are omitted;
the full query and head-weight projections are retained. Ideal transfer-only
break-even is well below the32768-key threshold, but the actual condition is:

`saved score + saved selection > new index gather + newly exposed ZIP wait + other changed overhead`.

At the threshold, there may be only about5–6ms left after transfer to pay for
lost overlap. A preceding40MiB gather historically took about15.9ms. The
original full score could hide more of it than half the score does. This is a
reason to measure the previous-ticket wait and producer/consumer timing instead
of attributing every end-to-end change to raw NIC bandwidth. At larger prefixes,
the saved computation grows while selected-index bytes per query stay fixed.

## What the131K pilot can establish

At131072tokens, approximately the latter half of the prompt qualifies. With
2048-row chunks/halves, the end-of-block threshold can include one extra block;
derive the exact count from both-rank `prompt_index` records. A1024-row half has
half the payload and more calls; do not reuse a4MiB-per-call estimate unchanged.

A simple continuous model with coefficient0.21ns/query-key pair, ratio2,
thresholdT=65536 and three layers gives gross saved score time:

`3 * 0.21e-9 * (P*P - T*T) / 8` seconds, for `P > T`.

If every incremental exchange cost1.8ms per2048eligible rows per layer,
the nominal model would be:

| Prompt tokens | Gross saved score | Added index exchange | Difference before exposed waits/other costs |
|---:|---:|---:|---:|
|131072|1.015s|0.173s|0.842s|
|262144|5.073s|0.518s|4.555s|
|524288|21.308s|1.210s|20.099s|
|1000000|78.412s|2.464s|75.948s|

**This is an illustrative model, not a forecast, acceptance result or request to
run the larger contexts.** It assumes the historical coefficient applies to
both current ranks, exposed GPU time dominates, transfer overhead scales as
assumed, and no extra overlap or scheduling penalty. Actual model timing can
disagree. Storage stalls can hide the entire apparent compute saving.

The131K pilot should be capable of exposing a small gain if the hypothesis is
right, potentially around a second on an approximately80s request under those
assumptions. The effect could be lost in process/storage variation. Larger
contexts improve the compute/selected-index ratio, but the current pilot must
first pass correctness and normal-mode AB/BA timing. Nothing here establishes
the2000tokens/s target or dual-Spark parity.

## Future correctness and feature gates

These are proposed extensions after the approved pilot, not additional active
GPU work or production windows.

1. **Odd eligible tails and offsets.** Test256/257/383/511-row eligible tails,
   plus255-row fallback. An odd half-split makes rank1's `first` odd and exercises
   `visBlock`'s aligned copy, correct global Q/W offsets, final padding and guards.
   For a4096-row chunk with128-aligned split boundaries, a total prompt of
   `131072+513` is a useful proposed shape (256/257 tail halves); confirm actual
   engine chunks from logs rather than assuming that mapping. Keep identical
   frozen token arrays across modes. Current even capacities leave room for the
   one padding row. Unsupported odd capacities can fail closed.
2. **Activation and ZIP boundaries.** Proposed cold lengths around65535/65536/
   65537 and chunk/replay boundaries. Require correct fallback below min rows,
   exact indices in check mode, then full output parity in unsynchronized normal
   mode. Test the two-ticket producer2 path first. Later test non-ZIP, no split,
   producer1 fallback and inflight1 only as separate declared configurations.
   No third ticket, stale shared scratch, duplicate preparation or deadlock.
3. **Cache and extension paths.** Persist/resume within each mode's distinct
   cache identity; cold/extension results must identify cached/uncached tokens.
   Never share incompatible persistent namespaces or purge original caches.
4. **Eight streams and mixed decode.** Start with small C8 requests, then one
   eligible long prefill beside the others decoding. Check stream isolation,
   capped chunk shapes, exact tokens, scheduling fairness, memory floor, no
   stale cidx/KV state, leaks, decode regression or starvation. Do not begin with
   eight concurrent131K requests merely because aggregate capacity is near1M.
5. **Vision.** Check long text surrounding image chunks: image spans correctly
   retain the original path; later text-only eligible chunks may use splitting.
   Compare vision outputs/API metadata and context accounting with the same
   image preprocessing and fixtures. Preserve tool/reasoning/DSpark behavior.
6. **Longer contexts only after promise.**262K is the next proposed expansion,
   followed by larger contexts only with fresh budgets and numerical/stability
   evidence. Check full prompt-endFP32, generated IDs, actual both-rank DMA-BUF
   route/calls/bytes, memory, NIC errors/retransmissions, clock state, storage
   activity and restored production. Check-mode synchronization can mask a race;
   never substitute it for the normal split-mode gate or report it as speed.

No source, model, network or runtime change was made to produce this report.
