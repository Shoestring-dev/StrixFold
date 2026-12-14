# DMA-on prefill: partitioned index-query rows

Status: **experimental, off by default; numerical pilot passed at 4K/32K/131K;
performance confidence remains limited**. The balanced pilot observed +1.375%
throughput and about 1.05 seconds less TTFT at 131K. The stage-adjusted confidence
interval includes zero; larger contexts are unmeasured and no rollout is selected.
See [measured results](DMA-INDEX-ROWS-RESULTS.md). This builds on source merge
`0500a666`; production remains the captured immutable `7c845b7` DMA-on build.

## Why this work

Previous matched measurements established that DMA-BUF works, but removing TCP
and tuning transfer geometry alone did not remove the GPU/Engram critical path.
See [the retained comparison](ORIGINAL-TO-CURRENT.md) and
[the original-production comparison](LONG-CONTEXT-COMPARISON.md). Those are
historical observations, not measurements of the newly merged source.

`weights.Loader` loads the index-query and index-head-weight matrices without
sharding. `prompt.indexer` then scores and selects the complete query-row set on
both ranks. The actual model config has 40 layers, index sources
`2,8,14,20,24,28,32,36`, candidate source `20`, and top-k `512`.
This first experiment covers only index-query layers **2, 8 and 14**, before
candidate-pool ownership becomes involved.

The hypothesis is that removing half the replicated score/top-k rows per rank
saves more GPU time than the extra selected-index exchange and its dependency
cost. This does not imply that total prefill time falls by half.

## Implementation

- `prefill_index_rows.zig`: mode parsing, even/odd row ownership and ticket
  exchange ordering. Rank 0 owns the first ceil(n/2) rows; rank 1 owns the rest.
  An odd request has one padding row at the end of the wire buffer.
- `prompt.indexer` / `indexSelectRows`: query projection, RoPE, quantization and
  weight projection retain their original full-row shapes. Each rank runs the
  existing score and top-k kernels only on its own rows. Selected **int64**
  indices are gathered into the full row order before sparse attention reads them.
  Candidate-source and later layers keep their original selection and pool state.
- `Chunk.initSharing`: each half retains its own registered index buffer.
  Ordinary split mode reuses the existing index capacity; check mode adds a
  private full-row reference buffer. A 2048-row half has an 8 MiB index buffer
  and sends 4 MiB at top-k 512. Both split halves remain independent.
- `prompt_tiles.attention`: eligible attention preparation happens before its
  producer ticket is reserved. The preceding ZIP ticket may overlap local
  score work, then finishes before the index ticket is acquired. The index
  ticket finishes before reserving the attention ticket. No third ticket or
  larger global queue is introduced. Attention output still uses producer tiles
  when enabled; the non-tiled fallback avoids running preparation twice.
- `RdmaProxy.bulkFor`: the new `prompt_index` site uses DMA-BUF even below the
  legacy slot threshold. An ordinary 4 MiB gather retains its existing route.
  Both one- and two-ticket DMA-BUF configurations use registered buffers.
  Existing producer/consumer fences, credits, completions and aborts are retained.
- `Model.planText`: enabled and check modes have distinct peer-handshake and disk
  cache identities. Off mode preserves the previous plan text.

Eligibility requires HIP TP2, DMA-BUF, the native 32-head/128-dimension score kernel, at least **256 query rows**, at least
**32768 compressed keys**, a power-of-two selection width, and a query layer
before the candidate source. Image chunks, edited attention output, BF16-wire
mode, Triton-only score configurations and unsupported layouts keep the existing path. Decode is unchanged.
The ratio-2 layers begin qualifying near 65536 input positions; 4K/8K/16K/32K
requests are regression controls, not expected recipients of this optimization.

## Modes and correctness

| serve.conf key | Engine environment | Behavior |
|---|---|---|
| `PREFILL_INDEX_ROWS=0` or empty | `TF_DS_PREFILL_INDEX_ROWS=0` or unset | Original replicated scoring |
| `PREFILL_INDEX_ROWS=check` | `TF_DS_PREFILL_INDEX_ROWS=check` | Full reference plus split/gather; compare every selected int64 |
| `PREFILL_INDEX_ROWS=1` | `TF_DS_PREFILL_INDEX_ROWS=1` | Split/gather eligible rows |

Set the same mode on both ranks. Enabled modes require DMA-BUF and a matching
new native build. The current branch controller deliberately retains its 7c
artifact pin and refuses a mismatched source tree; do not bypass it.

Check mode explicitly synchronizes before host comparison, reports each verified
layer/chunk, and aborts on a mismatch. It is **not a timing configuration**.
`index_rows_qualification.verify_logs` requires actual `prompt_index` transfers
on both ranks at long context, exclusively through `bulk_dmabuf`, matching call
and byte counts, and one exact-index check per gather in check mode. It rejects
staging routes, absent optimization work and timing runs containing check work.
Check-mode synchronization can change the memory schedule, so normal unsynchronized split mode must independently pass full-output numerical comparison. The normal benchmark also compares generated token IDs and full prompt-end FP32
vocabulary hashes, and refuses cached-token results.

The standalone `index_microbench.py` now checks contiguous half-row views,
odd tails and exact score/key/tile-max bytes against the full-row launch. It
refuses GPU initialization while model memory or an inference process remains
resident, even if an advisory GPU lock can be acquired. Its GPU extension has
passed nine tiny correctness cases on each host during an approved unloaded-GPU
window, including production query quantize/dequantize values. No microbenchmark
ran beside a resident production model.

## Builds and private qualification

The investigation uses a separate worktree and build outputs. Compilation is
capped at 2 GiB, zero swap, two CPU cores and an 8 GiB available-memory floor.
Large native/host-test compiler steps declare 1792 MiB; device compilers declare
768 MiB. HIP host latency tests wait for the native and ISA compiler dependencies
instead of measuring compiler contention. Default production behavior is not
changed by these build scheduling declarations.

`prepare_index_rows_bundle.py --receipt <native-build-receipt> --mirror` packages
only a clean, exact source-matched successful build. It includes the matching
launcher, native/tool SHA256 manifests and source archive. Optional SCP mirroring
verifies the archive and every file on Vivian. It never starts an engine and
never overwrites an existing bundle.

`dma_gain_trial.py` accepts `--matching-launcher` (both modes), or
`--matching-launcher B` for an old-artifact A/new-artifact B comparison. Only
private candidate startup uses that launcher. Stop and watchdog recovery keep
the immutable original launcher and captured configuration. The existing window
limits, memory guards, tmux requirement and strict active-service preflight remain.

The approved four-window pilot completed comparisons 1–3 below; context expansion
and stronger confidence remain pending. Reruns require appropriate interruption
authorization and the existing strict preflight:

1. Current 7c versus the merged candidate with index rows off, at 4K/32K/131K.
   This identifies incoming-source regressions separately from the new experiment.
2. One candidate artifact, off versus check, at 131K; then cache/ZIP boundaries.
   Reject any selected-index, full-FP32 or generated-token mismatch.
3. The same artifact, off versus split, at 4K/32K/131K in AB then BA windows.
   Use identical frozen inputs, declared filesystem warmups, zero prompt-cache
   hits, resource sampling and restored production between windows.
4. Expand to 262K and longer contexts only if the small gates pass. Retain short
   TTFT, decode, mixed-workload, eight-stream, vision and API regression gates.
   Do not repeat expensive million-token runs before the candidate is promising.

Example correctness comparison (replace BUNDLE with the prepared artifact name):

```bash
python3 tools/dsv41-hip/dma_gain_trial.py \
  --a-bundle BUNDLE --b-bundle BUNDLE --label index-check --order AB \
  --sizes 131072 --reps 1 --matching-launcher --require-index-rows \
  --a-env TF_DS_PREFILL_INDEX_ROWS=0 --b-env TF_DS_PREFILL_INDEX_ROWS=check
```

For timed comparisons use `1`, declare warmups, and run the reverse `--order BA`
in a separate bounded window. A check-mode comparison suppresses the speedup
field. Cold prompt-KV and cold filesystem state are separate conditions; existing
caches are never purged to create a benchmark.

The recorded production GPU-lock helpers were already absent before this work,
although both ranks and the API remained healthy. The strict window preflight
correctly refused an experiment. The explicitly approved captured-7c restart
re-established ownership before testing; the four windows restored owned helpers
and the same production identities. Preflight was not bypassed. The narrow repair
helper now refuses the healthy owned-helper state and is not a normal setup step.

`repair_active_gpu_locks.py --prepare` makes a private recovery snapshot without
stopping anything. It accepts only the known, healthy, idle 7c build with absent
helpers and no foreign GPU-lock owner. After explicit interruption approval,
`--restart <fresh-snapshot>` uses the existing independent recovery watchdog to
restart **only that captured 7c service**. It requires tmux, a snapshot at most
five minutes old, unchanged process start times/config/binary/kernel identities,
and strict verification of restored GPU-lock ownership. The recovery reserve is
five minutes. It cannot select the candidate and does not bypass window preflight.
Do not run `--restart` as part of source installation or an unattended build.

## Completed source validation

The immutable candidate is `dma-index-rows-01cbd3e6a0bd`, native source
`01cbd3e6a0bdd803c25a28f2f16b8497e9236ce9`. Both hosts have verified copies:
177 native files, 279 launcher files, matching source archive and manifests.
Both copies ran only in bounded private tests; no production activation was
selected. Later recovery tooling and evidence changes
do not change this native source or require another native build.

- Native build: 33/33 steps passed.
- Final HIP host target: 80/80 steps; 324 passed, 14 hardware tests skipped.
- Final CPU target: 33/33 steps; 302 passed, 2 skipped.
- Python host tests: 63 passed at build time; the final pilot tooling suite passed
  77 tests. Mocked controller and 10 row-cache checks also passed.
- An earlier CPU target failed one host-wake timing check: 5.328 ms against
  a 5 ms maximum. Its log is retained alongside the later passing source build.
- Both original production references (225 files per host) and current 7c
  artifacts (178 files per host), configuration and original checkout
  patches were verified unchanged. PIDs changed through approved restarts; the
  pre-existing absent lock helpers were repaired before private qualification.

[Raw build/check receipts and validation record](performance/snapshots/dma-index-rows-20261210/README.md)
include every failed, stopped and successful build attempt. Those historical
receipts are compilation/host checks. The later [pilot evidence](performance/snapshots/dma-index-rows-20261211/README.md)
contains actual GPU/model numerical checks, timing, API/C8/vision probes and recovery
proof; its performance confidence gate remains inconclusive.

## Research boundaries

AMD distinguishes synchronization and memory visibility from shared physical
memory: [coherence control](https://rocm.docs.amd.com/projects/HIP/en/docs-7.1.0/how-to/hip_runtime_api/memory_management/coherence_control.html)
and [asynchronous execution](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.2/how-to/hip_runtime_api/asynchronous.html)
(accessed 2026-12-10). These documents explain API semantics; they are not proof
of this machine's NIC/GPU interoperability. This experiment reuses StrixFold's
previously hardware-tested registration and DMA-BUF fencing mechanisms. The new
index-transfer schedule passed the two-rank pilot checks. Larger contexts and
long concurrent workloads still require qualification.

No NVMe, model, Engram table, quantization, context limit, network configuration,
original production reference or persistent cache has been changed.

## Source references

| Function | Source lines |
|---|---|
| `init` | [prefill_index_rows.zig:35–42](../../zig/src/families/dsv41/prefill_index_rows.zig#L35-L42) |
| `exchange` | [prefill_index_rows.zig:47–55](../../zig/src/families/dsv41/prefill_index_rows.zig#L47-L55) |
| `initSharing` | [prompt.zig:354–610](../../zig/src/families/dsv41/prompt.zig#L354-L610) |
| `attentionPreparePending` | [prompt.zig:925–1053](../../zig/src/families/dsv41/prompt.zig#L925-L1053) |
| `indexer` | [prompt.zig:1128–1169](../../zig/src/families/dsv41/prompt.zig#L1128-L1169) |
| `indexRowPlan` | [prompt.zig:1173–1187](../../zig/src/families/dsv41/prompt.zig#L1173-L1187) |
| `indexSelectRows` | [prompt.zig:1206–1243](../../zig/src/families/dsv41/prompt.zig#L1206-L1243) |
| `checkIndexRows` | [prompt.zig:1189–1204](../../zig/src/families/dsv41/prompt.zig#L1189-L1204) |
| `attention` | [prompt_tiles.zig:46–66](../../zig/src/families/dsv41/prompt_tiles.zig#L46-L66) |
| `bulkFor` | [rdma_proxy.zig:74–76](../../zig/src/families/dsv41/rdma_proxy.zig#L74-L76) |
| `gatherSubmit0` | [rdma_proxy.zig:113–132](../../zig/src/families/dsv41/rdma_proxy.zig#L113-L132) |
| `gatherBegin` | [rdma_proxy.zig:255–303](../../zig/src/families/dsv41/rdma_proxy.zig#L255-L303) |
| `planText` | [model.zig:908–924](../../zig/src/families/dsv41/model.zig#L908-L924) |
