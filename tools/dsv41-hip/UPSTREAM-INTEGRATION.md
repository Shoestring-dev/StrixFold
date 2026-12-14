# Integration of orenaksakal/StrixFold, 2026-12-10

Latest index-row pilot: [DMA-on measured results](DMA-INDEX-ROWS-RESULTS.md). Same-artifact off/on observed +1.375% at131K; stricter confidence remains inconclusive. Original references and historical tables below are unchanged.

The source merge imports [orenaksakal/StrixFold main at 1a221753](https://github.com/orenaksakal/StrixFold/commit/1a221753e3d335500e265542a8c7b51222f464b8)
into `jmejiaperez`, starting from a5f68799def8235ab1b3bb9eff74274dc61fefd9.
The common ancestor is 89dd6b715f69d6d56035bcca03f87a040d91db54.
The incoming history contains 74 commits after that ancestor; 76 files changed.
A merge commit preserves both histories. The pre-integration source is also kept
at `backup/jmejiaperez-before-orenaksakal-integration-20261210T210912Z`.

## Source and runtime status

This is a source integration. The existing immutable native build is still
**7c845b7**, and its original benchmark results remain historical evidence for
that build. This merge does not update a deployment directory, model, original
Engram table, production configuration, prompt cache, NIC, kernel or firmware.

**A new build and qualification are required before activating the merged code.**
The branch controller deliberately rejects a source tree that differs from its
validated 7c binary. Do not change its artifact pin to bypass that check. The
existing running service continues using 7c; updating source cannot enable new
kernels inside an already compiled binary.

The published figures in the incoming README describe the author's USB4 setup
and prompt suite. They are not measured gains for this Mellanox/RoCE pair.
No new throughput, TTFT, numerical-equivalence or dual-Spark-parity claim is made
for this source merge. Keep [the fixed original-production reference](performance/original-production.json)
and previous [short](ORIGINAL-TO-CURRENT.md) / [long](LONG-CONTEXT-COMPARISON.md)
comparisons unchanged.

## Incoming work

- HIP quantized GEMM/expert kernels, compact per-K2 dispatch, fused decode expert
  kernels, routing and drafting glue improvements.
- Compressed-attention side work, cache prefetch changes and reduced head-logit
  communication for greedy and sampled decoding.
- Engram row caching, fused worker decode and pinned-ring expert loading.
- Prompt-phase host waits, fill/decode cadence controls and copy-draft corpus
  handling across requests.
- Startup phase reporting, concurrent tokenizer loading, ROCM_PATH handling,
  benchmark tools and additional tests/documentation.

BF16 communication and expert strip repacking remain opt-in. The regular
communication profile remains FP32. Engram asynchronous I/O remains off unless
explicitly configured. Existing per-host RDMA configuration is retained; no USB4
network configuration is applied.

## Resolution of overlaps with this branch

Eleven files required manual conflict resolution. Integration also required
semantic adaptations in files Git could merge textually:

- Collective vtables contain both the direct DMA ticket/producer hooks and the
  new fused slot endpoints. A ticketed pending gather declines slot fusion and
  finishes through its own transport. Single-pending bulk transfers likewise
  decline slot fusion.
- Compact expert-job grids retain the prefix/range kernels that publish the
  two GPU producer regions. The full combine is not run twice.
- Ordered, deduplicated Engram reads retain original output order. Batched worker
  claims operate on unique tasks, decode their bytes once, then restore duplicate
  weight, scale and decoded rows. Host regression coverage compares every
  requested decoded row against the unfused reference.
- Split halves retain private registered gather buffers while sharing
  step-local scratch. Consumed attention-gather storage is reused for the same
  half's MoE output; BF16 wire buffers are registered when direct RDMA is used.
- HIP retains 4096-row solo prefill, the 2048-row shared-service cap and
  2048-row reservation extents. Explicit 2048/4096 compute widths coexist with
  persisted block boundaries and the replay-tail checks.
- ZIP may queue two disjoint DMA tickets when there is no deferred BF16 unpack.
  The optional BF16 path converts before gathering and uses the regular
  producer path, rather than publishing f32 prefixes as bf16.
- API capability/reasoning fields remain present. The existing gfx1151 timestamp
  adjustment, traffic diagnostics and producer-poll controls are retained.
- Smoke metadata expects all ten kernels after combining upstream's host-wake
  probe with this branch's bulk pattern/verification probes.
- Host fixtures initialize prefix-reuse state under the retained 4K default.
  Fake-backend tests wait for both submissions and hold a decoder callback when
  inspecting cancellation; the encoder-budget test observes the charge after
  the next reservation becomes ready. These remove races in the tests without
  changing scheduler behavior or numerical thresholds.
- Native compiler steps declare a 1536 MiB working-set estimate; HIP device
  compiler steps declare 768 MiB. With
  `zig build --maxrss 1879048192`, Zig can schedule the large compilations
  serially; an external cgroup still enforces the actual 2 GiB limit. This
  changes build scheduling only.

## Validation boundaries

Validation runs in a separate worktree. Compilation and host tests use an
isolated cgroup with MemoryMax=2 GiB, no swap, low priority and an 8 GiB local
MemAvailable floor. GPU test programs may be compiled but are **not executed**
while the production model remains loaded. Both recorded GPU-lock helper
processes were already absent before this integration; both rank processes and
the API were running. This pre-existing condition is recorded in the passive
baseline and must not be described as caused or repaired by the merge.

The full build log, resource receipt, conflict-resolution review and final
source/runtime identities are retained under
`~/tfp/prefill-optimization/results/orenaksakal-integration-20261210T210912Z*` and
`~/tfp/prefill-optimization/profiles/orenaksakal-integration-20261210T210912Z*`.
A rebuild alone does not qualify numerical output, long-context ZIP boundaries,
eight-stream behavior, vision, persistent-cache behavior or performance.
Those remain deployment gates for the new native artifact.

Final checks: native build **33/33 steps**, GPU test-program build **46/46 steps**,
CPU target **33/33 steps** (88 executed tests passed; other family checks cached),
and the standalone HIP family suite **309 passed, 14 hardware tests skipped,
zero failures**. Python tooling passed 56 tests, plus the mocked control test and
10 configuration checks. The first combined HIP invocation failed two latency
checks under compiler contention; the identical host executable passed alone
without changing thresholds. Earlier private build-scope OOMs and test races are
preserved in the archive. They are not inference OOMs or measured regressions.
The final source was compiled as an uncommitted merge; these outputs are not a
new immutable deployment artifact.

## Reproducing the source checks

The experiment archive under `performance/snapshots/orenaksakal-integration-20261210/`
records the commands, raw build logs, resource receipts and remaining failures.
The local validator sources `~/tfp/env.sh` for ROCm, uses the existing
`~/tfp/tri/kit/gfx1151` AOT kit, and runs these build steps **sequentially**:

```text
test
test-dsv41-hip-host
native-hip
dsv41-hip-gpu-test
```

Common build arguments are `-j1 --maxrss 1879048192 -Dhip-arch=gfx1151`,
`-Drocm=$ROCM_PATH`, `-Dhipcc=$ROCM_PATH/bin/hipcc`,
`-Dhip-include=$ROCM_PATH/include`,
`-Dhip-device-lib=$ROCM_PATH/lib/llvm/amdgcn/bitcode`,
and `-Dhip-triton-kit=$HOME/tfp/tri/kit/gfx1151 --summary all`.
`HIPCC_COMPILE_FLAGS_APPEND` and `HIPCC_LINK_FLAGS_APPEND` are unset. The
validator adds the memory cap, low priority, two-core affinity and available-memory
guard. The GPU build step compiles test programs; it does not run them.

Before qualification, use a fresh private cache root and matching new launcher
for the new binaries. Preserve the old native bundles and configurations for
rollback. Initial live checks must include full-FP32 logits/tokens, ZIP and
cache boundaries, eight streams, vision and API behavior before timed DMA-off/on
comparisons. The incoming `HEAD_ARGMAX=check` provides an additional decode
head comparison. Qualify prompt `spin` and `mwaitx` separately; the restricted
host validation has not established the new wait mode's latency guarantee.

The subsequent opt-in [index-row experiment](DMA-INDEX-ROWS.md) targets replicated long-context scoring. It remains unqualified and off by default; the active 7c deployment and original performance tables are unchanged.
