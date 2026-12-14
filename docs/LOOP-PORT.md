# LOOP-PORT — recurrent-depth looping into StrixFold (learn/loop)

Port map for the reference fork's patches `0069-dsv41-recurrent-loop.patch`, `0070-dsv41-adaptive-loop.patch` and
`0073-dsv41-v41-bf16-lora.patch` (read-only at
`/private/var/folders/3x/vtnyyt2n6md7d8w56fs6zfd80000gn/T/opencode/mikehutu/zig/patches/`). Every `file:line` below is
**this tree** (`strixfold-wt/loop`, branch `learn/loop`). Items I could not verify are marked **UNVERIFIED**.

## 1. What the reference does

- Opt-in, off by default: `TF_DS_LOOP=2|3` runs the core layers once per pass, T times; stock is T=1 and bit-identical.
- The core is layers 24..35 (half-open `[24,36)` from `loop.json`); the format's variants are R5-A@300 and R4-B'@200,
  T up to 4 (the reference's LCB run is R5-A@300, T=2).
- A ~35M-parameter adapter (`sushi-dsv41-loop-v1`) supplies (a) a WorkspaceEntry mix at the start of every pass after
  the first: `out = anchor + tanh(gs)*(s_hat-anchor) + gm*delta` per (token, hc stream), and (b) 8 LoRA pairs per core
  layer (`wq_a`, `wq_b`, `wkv`, `wo_a` per group, `wo_b`, shared `w1/w3/w2`) applied on passes ≥ 1.
- The entry's `a/b` is a rank factorization over the concatenated normalized anchor + current stream (`2*D` in).
- Coda layers 36..39 get their own LoRA part; DSpark taps at 37..39 therefore read loop-modified hidden states, not
  moved tap positions.
- LoopCD-Hidden (arXiv:2610.02185) after the last core pass: `pushed = mf + omega*(mf - rf)`, RMS-renormalized to
  `rms(mf)`, where `rf` is the previous pass (`prev`) or pass 0 (`first`); omega 0 disables it.
- Each pass needs its own 144-row window ring per core layer, so a recurrent pass never overwrites the context that the
  next pass (or pass 0) reads.
- Prefill chunks and decode rounds both loop; CUDA graphs and TP2 are kept; the shared expert is run unfused with
  `swiglu_limit` so its LoRA can be added.
- `0073` replaces the two fp32 LoRA GEMMs with fused bf16 tensor-core GEMMs and a bf16 delta add; `TF_DS_LORA_FP32=1`
  restores the fp32 sgemm path.
- Measured on 2× GB10 (reference header): 38.66 vs 63.59 tok/s c1 decode, LiveCodeBench all33 29/33 vs 26/33,
  −6.9% mean tokens, +0.5–0.8 GiB/rank, 56.83% DSpark acceptance.

## 2. Where each piece lands

### 2.1 Loop state and adapter weights

Our weights are loaded per rank from the lane's **rank cache** (`TF_DS_RANK_CACHE`): `model.zig:355-363` opens the
directory, finds this rank's file and index (`rank_cache.zig:1-3`, `rank_cache.open` `rank_cache.zig:127`), then
`weights.load` (`weights.zig:587`) builds `weights.Weights`/`weights.Layer` (`weights.zig:65-118`). The reference's
loop adapter is **not** in the rank cache: it is an extra f32 directory (`TF_DS_LOOP_DIR`) read after the checkpoint,
exactly as in `loop.zig`'s reference. The new state should be attached where the rings are allocated — after
`m.w = weights.load(...)` (`model.zig:372`) and after `m.rings` (`model.zig:524-529`), with a `loop: ?*loop.State` field
on `Model` (`model.zig:147`) and on `prompt.Engine` (`prompt.zig:121`). `Model.close` (`model.zig:589`) is the deinit
point. Allocate through `prompt.Arena.take` (`prompt.zig:100`), not `gpu.DeviceBuffer`, so buffers join the model's
lifetime. Adapter files: `loop.json`, `entry.safetensors`, `core/adapter.safetensors`,
`coda/adapter.safetensors` (`zig/src/families/dsv41/loop.zig`, `adapter_files`).

`loop.json` carries `core:[24,36]`, `passes`, `entry_rank`, `lora_rank`, `hidden`, `hc_mult`, `lora_scale`. Verify
`hidden`/`hc` against `Config` (`config.zig:39-121`) and `core_end <= layers`; the shipped `config.json` has 40 layers,
`hc_mult` 4, hidden 5120 (`config.zig:279-298` — the "our checkpoint" fixture). **UNVERIFIED** that the published
adapter's per-layer keys match our rank cache sharding (`wq_b` column, `wo_a` group, `wo_b` row, `w1/w3` column,
`w2` row): the reference shards for TP2 at load (`State.loadAdapterPart` in `0069`), so the port must do the same and
not assume a TP-pre-sharded file.

### 2.2 WorkspaceEntry and LoopCD

New HIP kernels (Section 4) with Zig wrappers in `ops.zig` (style: `ops.zig:93-124`), argument structs in
`hip_load.zig` `params` (`hip_load.zig:26-80`) and `ops.Ops` fields. Call sites:

- decode: inside `round.stretch` (`round.zig:1056`) around the core layer loop (`round.zig:1082-1125`), with anchors in
  `round.Round` (`round.zig:127-235`); reference layout: prelude `[li,24)`, copy `h`/`pre` to anchors, passes, LoopCD,
  coda `[36,end)`.
- prefill: `model.fillWhole`'s layer loop (`model.zig:1013-1070`, core hook around 1052-1065) and the split-chunk loops
  (`model.zig:1216-1248`); anchors in `prompt.Chunk` (`prompt.zig:196-320`). The anchor is `bf16 [rows, hc, hidden]`
  plus `fp32 [rows, hc]` for the carried pre-mix, matching `Chunk.h`/`Chunk.pre` (`prompt.zig:196-260`).

LoopCD needs `rms(mf)`/`rms(pushed)` over `hidden` per (token, hc stream), i.e. the same row reduction as
`entry_prep`; the reference folds both into one block (`tf_ds_loop_cd_kernel`). Our `dense.hip`/`aux_hc.hip` are the
models for a wave-wide reduction with LDS (Section 4). Buffers: `s_first`/`s_prev` are per-forward, `[round_rows or
chunk_cap, hc, D]` bf16; at `chunk_cap=2048` that is 83.9 MB each (`2*4*5120` bytes/token), so allocate only the
selected `CdRef` (reference allocates one of the two).

### 2.3 Per-pass KV isolation

Our sparse attention's ring has three inputs: `wsrc` (the window key plane), `wlo` (row list; int64 `[1]` zero in ring
mode), `ring` and `ring_rows` (`tri_attn.zig:40-73`). In ring mode a key row is
`wbase[row] + pos % ring_rows`; `round.zig:527-529` builds `wbase = slot * 144`, `wslot = wbase + pos % 144`, and
`ring_rows = window + ring_extra = 144` (`round.zig:583`, `prompt.zig:57`). The plane per layer is
`streams * ringBytes`, `ringBytes = 144*head_dim*2` (`prompt.zig:170-173`), allocated at `model.zig:524-529`; a
stream's slice is `ring + slot*ringBytes` (`model.zig:931-934`; prompt path takes it as the `ring` argument,
`model.zig:1059`).

A pass gets its own ring in one of two ways:

1. **Separate per-pass plane** (the reference's choice): allocate `(T-1) * (core_end-core_start)` more
   `streams * ringBytes` pieces and select them per pass — `rings_pass[p][li]` instead of `rings[li]` into
   `round.forward` (`model.zig:1322`) and `fillWhole` (`model.zig:1059`). `wbase`/`wslot`/`ring_rows` stay unchanged:
   each pass's plane is a full per-slot copy, and slot = `position % 144` within it. Zero every pass plane at open
   (`model.zig:526` pattern) so a reading pass sees no stale keys.
2. **Pass as an extra slot dimension**: one plane per layer of `T * streams * ringBytes`; a pass's base becomes
   `(p*streams + slot) * ringBytes` for the prompt path and `wbase = (p*streams + slot) * 144` for decode, while
   `ring_rows` stays 144. This is what `loop.State.ringSlot` encodes; it avoids new pointers but changes the glue rows
   that `round.setGlue` writes (`round.zig:513-530`).

The reference uses (1), and that is the safer mapping because `wbase` is a host-written per-round row index. Whichever
is used, a pass that is *skipped* for one round leaves its rings behind: adaptive T must copy pass 0's newly written
rows into the other passes' planes (the `0070` `Model.mirrorPassRings`) or keep T fixed.

### 2.4 Hooks

| Reference hook | This tree |
|---|---|
| `prompt.Engine.loop` | `prompt.zig:121` (field near `Engine`'s `kv`/`ring` fields `prompt.zig:135-150`) |
| `round.attention(..., lora_on)` | `round.zig:572`; q/kv norm `round.zig:644`; sparse call `round.zig:760-781`; wo_a/wo_b `round.zig:784-807` |
| `round.moe(..., lora_on)` | `round.zig:814`; shared expert already has an unfused path `prompt.sharedExpert` (`prompt.zig:1220`) |
| core pass loop in `stretch` | `round.zig:1056` (layer body `round.zig:1082-1125`); flatten the body or wrap it as the reference's `RunLayer` |
| graph key must include T | `round.Graphs.Key` `round.zig:946` has `{rows,bucket,stretch}`; add pass/T (as `0070` added `mode`) |
| prefill layer loops | `model.fillWhole` `model.zig:1013`; split halves `model.zig:1216` and `model.zig:1243` |
| prompt attention/moe LoRA | `prompt.attention` `prompt.zig:827` → `sparseAttn` `prompt.zig:909`; `prompt.moe` `prompt.zig:1135` |
| weights / shared expert | `weights.zig:65-118` (`Layer`, `Experts`, `shared`), loader `weights.zig:361`, shared-alone `weights.zig:552` |
| model state/snapshots | `model.zig:147`, `open` `model.zig:260`, `close` `model.zig:589`, `snapBytes` `model.zig:822`, `snapCopy` `model.zig:834` |
| lanes | `lanes.zig:626` (`Snap`), fill `lanes.zig:1162`, verify `lanes.zig:1316`, save `lanes.zig:1647`, restore `lanes.zig:2528` |
| draft | `draft.zig:58` (`Pool`), `draft.zig:272` (`taps_w`), `absorb` `draft.zig:386`, `absorbMany` `draft.zig:408`; taps read at `round.zig:1098-1100`, absorbed in `model.verify` `model.zig:1342-1352` |
| exports | `dsv41.zig:18-60`: add `pub const loop = @import("loop.zig");` (also `refAll` at `dsv41.zig:69+`) |
| per-request policy plumbing | `core/engine_api.zig:48-78` (`Request`), `core/lane_host.zig:529-556` (`Stream.init`), `core/lanes/stream.zig:178-205` |

The shared-expert LoRA is the one structural mismatch: our stock checkpoint stores the shared expert as the experts
table's last entry (`weights.zig:92`, `weights.zig:361-431`), and `weights.Layer.shared` exists only for a dense w2 or
an edited output (`weights.zig:25-26`, `weights.zig:552-563`). The reference adds separate `shared_w1/w3/w2` EXL3
linears and zeroes the routed slots' shared weight (`0069` `zeroSlotWt`). Either load the three shared linears apart
(reusing `SharedFfn` + `prompt.sharedExpert`) or add the LoRA inside the experts' shared-slot epilogue; the former is
the reference's path and needs a loader change.

## 3. LoRA GEMMs: cublas → hipBLAS/hipBLASLt

- `blas.zig:6-8` picks `cublas.zig` on CUDA and `hipblas.zig` on HIP. `hipblas.zig` is a dlopen wrapper of
  `libhipblas.so.3` with `hipblasSgemm` (fp32) and `hipblasGemmEx` (bf16 in / fp32 out), handle forced to
  `HIPBLAS_ATOMICS_NOT_ALLOWED` and host pointer mode, 32 MiB workspace (`hipblas.zig:44-63`).
- **There is no `hipblaslt.zig` in this tree.** `cublaslt.zig:52-131` is CUDA-only (`libcublasLt.so`, `CUDA_R_16BF`) and
  serves the CUDA-only vision tower; HIP serves text only (`hipblas.zig:5`). A fused bf16 LoRA path on HIP either uses
  `hipblasGemmEx` or needs a new wrapper. If Lt is wanted, the calls to wrap are
  `hipblasLtMatmulDescCreate/SetAttribute`, `hipblasLtMatrixLayoutCreate`,
  `hipblasLtMatmulPreferenceCreate/SetAttribute`, `hipblasLtMatmulAlgoGetHeuristic`, `hipblasLtMatmul` (and the
  destroy functions), mirroring `cublaslt.zig:92-131`. Their exact ROCm signatures are **UNVERIFIED** here (no HIP
  headers in the tree; the box uses `/opt/rocm/include`).
- Shape note: the reference calls `sgemm(x, a)` with `a` stored `[in, rank]` and `sgemm(mid, b)` with `b` stored
  `[rank, out]`. `hipblas.zig:80-84` `xwT` computes `x · wᵀ` for `w [n,k]`, so it fits neither as-is; a sibling
  `xn` (row-major `x·W`, `W [k,n]`, same `hipblasSgemm`, `A = W`, `lda = n`) is needed. `gemmBf16`
  (`hipblas.zig:89-93`) has the same transposed-weight convention.
- Precision caveat: the reference's `0069` math is **fp32 sgemm**, so the parity path on HIP is `hipblasSgemm` with
  f32 inputs (`xwT`'s call shape) and no bf16 round trip. `0073`'s fused path pre-scales `B` to bf16, accumulates in
  fp32, writes bf16, and adds the delta in bf16 — a different rounding, and torch on ROCm dispatches bf16 matmuls to
  hipBLASLt, not hipBLAS, so **bit-equality with torch is not expected**; the reference's own parity claim (5/5, 0–1
  ULP vs `math_ops.py`) was measured on CUDA. `HIPBLAS_ATOMICS_NOT_ALLOWED` makes our hipBLAS results deterministic,
  but not necessarily torch's. **UNVERIFIED** until a HIP fixture comparison exists.

## 4. HIP kernels for the loop ops

New file: `zig/kernels/hip/dsv41/loop.hip`, registered in `zig/kernels/hip/dsv41/registry.json` (the `required.dsv41`
list at lines 3-30, or a new group), its argument structs in `abi.h`, Zig `extern` structs in `hip_load.zig:26-80`,
wrappers in `ops.zig` and fields on `ops.Ops` (`ops.zig:22-90`). Build flags are fixed by
`zig/build/hip_dsv41.zig:20-29`: `-ffp-contract=off`, `-fno-fast-math`, `-fdenormal-fp-math=ieee`; these are part of the
numerical contract.

Kernels (reference names, `0069`):
`tf_ds_workspace_entry_prep` (RMS of anchor and s, pair/s_hat), `tf_ds_workspace_entry_mix` (bf16 out),
`tf_ds_loop_cd`, `tf_ds_bf16_to_f32_strided`, `tf_ds_lora_add_bf16` (round the fp32 delta to bf16 before the add),
`tf_ds_add_f32`, `tf_ds_swiglu_limit` (unfused shared expert) and a zero-slot kernel.

Model them on:
- `glue.hip:29` (`bf16_to_f32`, exact) and `glue.hip:42` (`add2_bf16`, the bf16 rounding pattern); `glue.hip:50/67`
  for row moves.
- `aux_hc.hip:1-60` for a row reduction whose terms are added in a fixed column order and whose weights are staged in
  LDS (the reference's block reduce over `D=5120`, one block a row).
- `dense.hip:129-170` for a small elementwise/SwiGLU kernel with `__launch_bounds__(256)`.
- `exl3.hip` for tile/wave idioms if the entry GEMM is fused later.

`ops.zig:93-124` (`toF32`/`add2Bf16`) is the wrapper style; `ops.zig` has no strided bf16→f32 (the reference's
`tf_ds_bf16_to_f32_strided`), so that one is new. The entry GEMMs should stay on `blas` (Section 3), not in kernels.

## 5. Adaptive T (`effort_think`)

Effort is a **server** concept in this tree, not a lane/engine field:

- `server.zig:45` `reasoning_effort`, resolved per request by `Server.effortFor` (`server.zig:162-166`) and turned into
  the template's number by `effortValue` (`server.zig:168-172`); `prompt.zig:19-33` passes both into the chat template.
- The chosen effort lives in `chat.zig`'s `Prepared.effort` (`chat.zig:163`); thinking is `Generation.thinking`
  (`chat.zig:364`). Effort is **not** forwarded in `api.Request` (`core/engine_api.zig:48-78`).

Think state is on the lane stream:

- `Stream.think_open`, `think_budget`, `think_close`, `think_end`, `loop_guard`, `loop_period`
  (`core/lanes/stream.zig:188-198`), initialised at `stream.zig:251`; `loop_guard` detection in
  `loopCut`/`detectLoop` (`stream.zig:54-70`). `Info.loop_guard` is the engine's advertised support
  (`core/engine_api.zig:125-126`).

Consequences for `effort_think`:

- Add a per-request policy (the reference's `loop_policy` u8: always/off/think_only/margin) to `Request`
  (`core/engine_api.zig:48-78`), map it in `core/lane_host.zig:529-556`, and store it on `Stream`; add `wantsLoop()`
  (keyed on `think_open`) and a grouping key if streams with different T share a round. None of that exists now.
- Effort has to be resolved in the server and sent down with the request; a lane alone cannot see it.
- T is currently uniform per `round.forward` (`model.zig:1318-1325`) and per graph key (`round.zig:946`), so mixed-T
  rounds need a mode in `Graphs.Key` and either grouping in `core/lanes/engine.zig:271` or a per-window T check.
- `loop_guard` closing the think block mid-reply changes `think_open`, so a `think_only` policy would switch T (and
  graph/ring path) mid-request; the reference's margin/always modes avoid that. If T is keyed to `think_open`, every
  ring-mirroring and graph-capture path must handle the switch.

## 6. Interactions

- **DSpark.** Taps are layers 37..39 (`config.zig:294`), read after the mix (`round.zig:1098-1100`), absorbed into
  per-stream drafter rings (`draft.zig:58-80`, `draft.zig:386-430`); the drafter's own pass (`model.pass`,
  `model.zig:1436`) never loops. Tap positions do not move, but their values do (core + coda LoRA), so acceptance and
  draft quality change. Reference kept `DRAFTS=1` and measured 56.83% acceptance; **UNVERIFIED** on our boxes.
- **Prompt cache / `TF_DS_PROMPT_DISK_DIR`.** Disk tier settings and directory: `disk.zig:26-40`
  (`TF_DS_PROMPT_DISK_DIR` at `disk.zig:37`); served values come from `serve_lib.sh:260-264`. A kept state is the
  slot's window rings plus ratio-2 positional stores only (`model.snapBytes` `model.zig:822-832`,
  `snapCopy` `model.zig:834-852`). Pass rings are **not** included, so restoring a looped prompt would restore only
  pass 0's window and leave passes 1..T−1 stale. Add `(T−1)*core_layers*ringBytes` per slot to `snapBytes`/`snapCopy`
  (the reference did), or refuse prompt-cache/disk reuse while the loop is on. The loop's boundary vectors (`h`
  anchor, `s_first/s_prev`) are per-forward and need not be kept; the pass rings do.
- **Snapshots.** `lanes.Snap` (`lanes.zig:626-637`) allocates one buffer of `snapBytes` (`lanes.zig:1637`), saves at
  a chunk end (`lanes.zig:1647`) and restores (`lanes.zig:2528`). Loop-enabled snapshots are larger and versionless:
  a state saved with T=1 can be offered to a T=2 run unless the cache key includes the loop mode. **UNVERIFIED**
  whether the reference keyed the disk tier on loop config.
- **Environment plumbing.** The box's `serve_env` starts each rank with `env -i` and an allowlist
  (`tools/dsv41-hip/serve_lib.sh:200-282`); `TF_DS_LOOP*` must be added there, or the server never sees it. The
  reference forwarded the switches "to both ranks via start.sh"; ours needs the same explicit addition.
- **`loop_guard`.** Unrelated to recurrent depth despite the name. It looks for an exact ≤64-token cycle after 256
  tokens while thinking, then forces the think close and latches (`core/lanes/stream.zig:26-70`, `stream.zig:311-340`).
  If T keys on `think_open`, the guard's close is a T switch; report both in logs/metrics distinctly.

## 7. Top three risks, and what a box build must prove first

1. **Per-pass ring correctness (silent wrong tokens).** The pass planes are only valid if every pass writes every
   round; a skipped pass, a prompt chunk that starts mid-ring, or a wrong `wbase`/`ring_rows` yields plausible output
   with no fault. Prove, in order: (a) T=2 with zeroed entry gates and LoRA-B must be **bit-identical** to stock on the
   same prompt (reference `TF_DS_LOOP_ZERO` identity check); (b) T=2 with the adapter must match a PyTorch
   `math_ops.py` forward for one 16-row decode window and one 2,048-row prompt chunk; (c) then a 1M-context serve with
   `--parallel 4`.
2. **Numerical parity of the LoRA/entry path on HIP.** Our only HIP BLAS is `hipblas.zig` (`hipblasSgemm`/`GemmEx`);
   there is no `hipblaslt.zig`, and torch's ROCm bf16 path is hipBLASLt, so `0073`'s fused bf16 bytes will not match
   the reference's CUDA measurements. The port must choose fp32 sgemm as the parity path and prove each new kernel
   (`entry_prep`, `entry_mix`, `loop_cd`, `lora_add_bf16`) against `math_ops.py` at 0–1 ULP before any full forward.
3. **Memory, graphs and snapshot growth.** Per-pass rings are 13.5 MiB/rank at T=2 (12 core layers × 4 streams ×
   144 × 512 × 2 B), and prompt anchors are 83.9 MB each at `chunk_cap=2048` (up to two with LoopCD); capture also
   adds T core passes to every graph (`round.Graphs`, `round.zig:936-985`). `snapBytes`, the arena
   (`prompt.zig:65-110`: 256 MiB blocks, 64 MiB own blocks) and the disk tier must all be sized for it, or the first
   long prompt fails at open/save rather than at a check. Prove memory and a snapshot save/restore across a looped
   prompt on both boxes at full context.

Exact commands (verified against the scripts, not yet run on the boxes by this session):

```
# host gate for this patch (macOS, no GPU)
$HOME/opt/zig-aarch64-macos-0.17.0/zig ast-check zig/src/families/dsv41/loop.zig

# box, from a clean committed tree (tools/dsv41-hip/BUILD_AND_RUN.md §2)
tools/dsv41-hip/zig_build.sh install
tools/dsv41-hip/zig_build.sh test test-dsv41-hip-host native-hip dsv41-hip-gpu-test \
    -Dhip-triton-kit=$HOME/tfp/tri/kit/gfx1151
tools/dsv41-hip/run_gpu_tests.sh        # GPU lock: smoke, ABI, glue
```

Once wired, the identity gate is a two-box serve with `TF_DS_LOOP=2` and `TF_DS_LOOP_CD_OMEGA=0` and the adapter's
gates/B zeroed, comparing `TF_DS_ROUND_LOGITS_SHA=1` lines against a stock run; the switches must first be added to
`serve_lib.sh`'s allowlist. The exact serve invocation and the logits comparison are **UNVERIFIED** because the
wiring does not exist in this patch.
