# Splitting the prefill indexer between the two ranks

Status: **spike**. The plan, the switch (`TF_DS_IDX_SPLIT`, default off) and its host tests are in
`zig/src/families/dsv41/indexer_split.zig`; the collective that carries the selections is specified below and left as a
`TODO(indexer-split)` in `prompt.zig`. Until that gather is wired, an eligible chunk is refused
(`error.IndexerSplitNotWired`) rather than served an incomplete selection. With the switch unset nothing changes:
no new collective, no new allocation, the replicated loop exactly as today.

The idea (row blocks split between the ranks, one all-gather of the int64 selections per chunk) is the reference
`0001-c7-indexer-split` recipe's, credited there to drowzeys (GLM-5.3-Flash recipe). No code was copied.

## 1. Survey: where the prefill indexer runs

| Path | Where | What it does today |
|---|---|---|
| Prompt chunks | `prompt.zig:indexer` (`prompt.zig:1044`), called from `attention` for a compressed layer with `idx_wq_b` | q projection (`idx_wq_b`), RoPE, FP4 of the queries; the heads' weights (`rowmm2`/`gateLogits`/`xwT`); then a loop over row blocks of the chunk: `indexScore` + (`topkSelectPruned` or `topkSelect`+`torchTopk`), the selection into `ch.cidx` (`prompt.zig:1117-1144`) |
| Row blocks | `prompt.zig:1069` | `rb = max(16, min(n, 2^26 / (4 n_comp_end)))`, so a block's `[rb, n_comp]` int64 keys stay under `key_elems = 2^24` (`prompt.zig:52`) |
| Index keys | `Caches.idx_codes` / `idx_scales` (`prompt.zig:688`), written by `kvSourceUpdate` (`prompt.zig:975-1015`) with `tri_attn.fp4Store` | one copy per rank, identical bytes |
| Decode rounds | `round.zig:697-751` | the same indexer over `R` rows, also replicated on both ranks; no row blocks |
| Candidate source and after | `prompt.zig:1128-1140` | fp32 scores, pool (`poolPick`/`applyPool`), `topkIndices`; **not** the keyed path, so not a split candidate |
| Kernels | `tri_index.zig:68` (`indexScore`), `:143` (`topkSelect`), `:162` (`topkSelectPruned`), `:174` (`scoreKeys`); HIP: `aux.index_rows` (`zig/kernels/hip/dsv41/aux_index.hip`, `registry.json` entry `aux.index_rows`), `aux.topk_indices` (`registry.json` entry, the candidate pool's), the Triton-derived `tri._index_score*` / `tri._topk_*` | each row's scores and selection depend on that row only (`aux_index.hip`: "A row's results depend on its own inputs only") |

**Are the indexer's row blocks already split across ranks anywhere?** No. `grep indexer|idx|topk|compress` shows only
column/head splits (attention, MoE, Engram) and the Engram rows upload's buffer offsets (`prompt.zig:1587`); the prompt
`indexer` loop, the decode round's indexer and the candidate path all run every row on every rank. `prompt2d.zig`
(the CUDA four-node split) has no indexer code at all.

**Which collective would carry the selections.** All transports implement one contract, `coll.Coll`
(`coll.zig:90-191`): a stream-ordered `allGather(site, send, recv, count, dtype, stream)` that writes rank `r`'s block
at `recv + r * bytes`, a `Site` (phase + layer), and an `exchange` that only the CUDA four-node path uses
(`tcp_coll.zig` leaves `exchange` null). The carrier is therefore **`Coll.allGather`, with a new phase
`coll.Phase.prompt_idx`** – not `exchange`:

| Transport | `all_gather` | Small variable payload per chunk |
|---|---|---|
| `tcp_coll.zig` "tcp_host" (`:237`) | copies this rank's block to pinned `tx`, exchanges on `tcp_wire`, queues the peer's block into `recv` | yes: `ensure(bytes)` grows the pinned staging to the largest call; the 48-byte header carries site and size, compared against the peer's |
| `tcp_proxy.zig` (`:396`, `:411`) | two kernels and a proxy thread over a mapped slab | yes up to `TF_COLL_SLOT_KIB` (4.25 MiB default) per rank; larger falls back to tcp_host's eager begin/end |
| `rdma_proxy.zig` (`:111`) | the same slab/slot protocol, each exchange one RC write with immediate | same slot limit and fallback |
| `comm.zig` NCCL (CUDA; `:84`) | `ncclAllGather`, site ignored | yes, any size |

The TCP wire fails a call with `Mismatch` when the peer's sequence, site or byte count differs (`tcp_wire.zig:188-305`),
so both ranks must issue the same gathers in the same order with the same sizes. The size may vary from call to call
(it is per call, not a fixed slot); it does not here: `big` depends only on `n` and `rb`, `kk = 512` above the threshold.

## 2. Design

### 2.1 Threshold and chunking rule

- Threshold: a chunk's end reaches **65,536 compressed keys**, i.e. `n_comp_end >= 65,536` where
  `n_comp_end = (chunk_start + chunk_rows) / ratio` for a whole chunk (a split half's `n` is its rows). This
  checkpoint's keyed layers are its ratio-2 layers
  (`compress_ratios [0,0,2,...,2,1,...,1]`, candidate source 20), so the first eligible chunk ends at token **131,072**.
  A future ratio-1 keyed layer would qualify from token 65,536; `indexer_split.Rules` carries the ratio.
- Chunking: the split introduces **no new prompt chunks**. A prompt already runs in `model.chunk_rows = 2048`-row
  chunks (or 1,024-row halves under `TF_DS_PREFILL_SPLIT`), and the indexer is called per compressed layer per chunk.
  Eligibility is per (layer, chunk): the same chunk may split on one layer and not another if their ratios differ.
- Why a threshold at all: the split's saving grows with `rows x compressed_keys`, the gather's cost does not. Below the
  threshold the gather's per-call cost dominates, so the replicated loop runs. The constant is the reference's, not
  measured on USB4 (see §4).

### 2.2 What each rank computes

For an eligible layer of an eligible chunk:

- Both ranks still compute the row-parallel prefix identically: `idx_wq_b` of `ch.qr`, RoPE, `fp4QdP2`, the heads'
  weights, the `vis` upload. These are cheap next to the scores and already run on both ranks today.
- Rank 0 runs the row blocks covering **[0, h0)**, rank 1 those covering **[h0, n)**. `h0` is the block boundary that
  evens the two parts' rows most (`partitionRows`): `h0 = s * rb` minimizing `max(s*rb, n - s*rb)`, ties to the lower
  `s`; one block or none means rank 0 alone.
- Every block keeps the replicated loop's `r0`, `m`, input pointers, `vis` view, `keys` offsets and launches. The
  boundary is a multiple of `rb`, so no row moves to another block and no block changes shape. Each row's score bits
  and selection bits are therefore the replicated loop's.
- The rows' selections (`ch.cidx[r0:r1]`, int64 `[rows, kk]`) are exchanged, not recomputed.

### 2.3 The collective that carries the selection

One all-gather per eligible (layer, chunk), after the layer's last row block and before its sparse attention:

```zig
const row = kk * 8;                                  // bytes of one row's selection
const big = @max(h0, n - h0);                        // rows the larger part holds
const send = if (e.comm.rank == 0) ch.cidx else ch.cidx + (n - big) * row;
try e.comm.allGather(.at(.prompt_idx, li), send, ch.keys, big * kk, .i64, e.s);
if (e.comm.rank == 0) {
    // rank 1's own rows [h0, n) start `h0 + big - n` rows into its block, i.e. `big + h0 + big - n` here
    try e.ops.copyRows(e.s, ch.keys + (big + h0 + big - n) * row, row, ch.cidx + h0 * row, row, row, n - h0);
} else {
    try e.ops.copyRows(e.s, ch.keys, row, ch.cidx, row, row, h0);
}
```

- `send` is each rank's own selection, contiguous: rank 0 from row 0 (its `[0, h0)` first), rank 1 from row `n - big`
  (its `[h0, n)` last). When `big` is larger than a rank's own part, the excess rows in its send range are the peer's
  rows (uninitialized on that rank): they are gathered but never copied out, and the copy offsets above skip them.
- `recv` is `ch.keys`, which is free by then: the block launches before the gather on the same stream are done with it,
  and the gather's upload into it is queued on that stream, so the next layer's blocks are ordered after it.
- Site: `coll.Phase.prompt_idx`, `layer = li`. The phase is a new enum value after `two_pair` so no existing phase
  value changes; only the two ranks of one deployment see it. The layer index makes a mismatch name its layer.
- Order: layer by layer, one gather per eligible layer, in the forward's existing order. Non-eligible layers issue
  nothing, and whether a layer is eligible is rank-invariant (config + chunk shape), so both ranks pair every call.
- Transport: `TF_COLL_KIND=host` moves it eagerly through tcp_host (one `tcp_wire` exchange, ~2-4 MiB a rank);
  `proxy`/`rdma` put it in a 4.25 MiB slot (device `coll.stage`/`coll.collect` plus the proxy thread), which is the
  usual path at this size; a smaller `TF_COLL_SLOT_KIB` sends it through tcp_host instead. All three move the same
  bytes and fail identically.

### 2.4 Buffers and sizes

| Buffer | Size | Where |
|---|---|---|
| `ch.keys` (int64 `[rb, n_comp]`, at most `key_elems`) | `ke * 8` with `ke = min(cap * max_comp, key_elems)` = 128 MiB at long contexts, allocated once per `Chunk` from the arena (`prompt.zig:428`) | reused as the gather's recv `[2, big, kk]`; the fit test is `2 * big * kk <= ke` in `splitOf` |
| `ch.cidx` (int64 `[cap, index_topk]`) | `cap * 512 * 8` = 8 MiB at cap 2,048, 4 MiB at cap 1,024 (`prompt.zig:431`) | the selection, already there; the gather's send |
| pinned staging (tcp_host) | grows to the largest gather in the process (`tcp_coll.zig:127-145`) | prefill attn/MoE gathers (40 MiB at 2,048 rows) already set it; this adds nothing |
| proxy slab (tcp_proxy/rdma_proxy) | `TF_COLL_SLOT_KIB` per slot (4.25 MiB default), `TF_COLL_SLOTS` slots | one slot per gather; no new allocation |

Worst-case payload: a 2,048-row chunk, `rb = 33` at ~500K compressed keys, gives `h0 = 1,023`, `big = 1,025`, so
`big * kk * 8 = 4,198,400 B` a rank (total 8 MiB on the wire, each direction 4 MiB). That is under the default
4,456,448 B slot. A `TF_DS_PREFILL_SPLIT` half (1,024 rows) at the same depth is `528 * 512 * 8 = 2,162,688 B` a rank.
Above the threshold `kk = 512` always; below it the split never runs. No buffer is allocated for the gather.

### 2.5 Below the threshold: replicated, unchanged

`splitOf` returns `split = false` when any of: the switch is off (the default); `e.world != 2`; `e.comm.world != 2`;
a 2D node is present; the path is not keyed (the candidate source and the layers after it); `n_comp_end < 65,536`;
`kk == 0`; fewer than two row blocks; or `2 * big * kk > ke` (the keys buffer's actual elements). Then `prompt.zig`
runs the existing loop `r0 = 0 .. n` on both ranks with no collective, no plan and no new memory: exactly today's
bytes and calls. An 8K prompt has no eligible chunk; a 128K prompt's last chunk *ends at* 131,072 and is the first
eligible one.

### 2.6 Determinism: the same selections, and how to prove it

The argument is row invariance plus byte movement:

1. A row's scores depend only on its `q`, `w`, `vis` and the key cache; the kernel's row groups and key-tile splits
   never mix rows (`aux_index.hip`). The top-k is per row (`_topk_sel`, `ops.topkI64` launches one workgroup a row,
   `_topk_finish`), including `topkSelectPruned`'s tile top-k, which is per row over that row's own tile maxima.
2. The split keeps each row in the same block with the same `r0`, `m`, pointers and `vis` view (the boundary is a
   multiple of `rb`, and `r0 * 8` stays 16-byte aligned so `visBlock` takes the same path). Only the issuing rank
   changes.
3. The gather moves int64 ids and `copyRows` moves bytes; no arithmetic touches the selections, and rank order in
   `recv` is fixed by `allGather`'s contract. The rows copied out are the owner's exact rows.
4. Therefore each row's `cidx` bits are the replicated loop's. What is *not* proved by construction is that nothing
   outside the row (a driver-level tie-break, a hidden shared counter) enters `ops.topkI64`; the box check below is
   what closes that.

How to prove it on the pair (after the gather is wired):

- Host: the partition math is tested (`zig test zig/src/families/dsv41/indexer_split.zig`): coverage, no gaps or
  overlaps, block alignment, the min-max boundary, the threshold crossing, eligibility, determinism.
- Pair, values: run the same fixed greedy prompt with `TF_DS_IDX_SPLIT` unset and `=1`, `TF_DS_LOGITS_SHA=1` on both
  ranks, and compare (a) every `{"prompt_logits": ..., "sha256": ...}` line in `rank0.log`, (b) the reply's token
  hash, (c) `TF_DS_ROUND_LOGITS_SHA=1`'s per-window digests if the reply is verified, with
  `TF_LANES_FROZEN_TIMING=1` so draft widths cannot differ between the runs.
- Pair, selections: the stronger check is a debug dump of `ch.cidx[0:n, 0:kk]` for each split layer (a
  `Probe.dump`-style write behind an env, not in the serving path) and its SHA-256 per layer; equal digests at every
  layer prove the selections, not just the final tokens. This is not implemented in the spike.

### 2.7 Failure and abort

- **Switch disagreement.** When on, the identity text carries ` idx_split=1` (`model.planText`, last field). The
  transport's handshake compares the plan key by key and refuses the open with `Mismatch`, logging the differing keys
  (`tcp_coll.handshake`). When off, the text is byte-identical to today's.
- **A call-sequence disagreement** (a config difference the plan text missed): the wire header carries sequence, site
  and size; the peer fails the exchange with `Mismatch`. `TF_COLL_PROGRESS_MS` (or `TF_COLL_GPU_WAIT_S` for a device
  wait) ends a call whose peer never arrives with `Timeout`.
- **Poisoning.** The first failure poisons the `Coll`: that call and every later one return the same error
  (`coll.zig:11-13`). `prompt.fillChunk` propagates it; `lanes.refused` reports the request; `lanes.ended` sees the
  pair broken and rank 0 exits with status 3 after ~0.5 s (`pair_exit.zig`), rank 1 when the control link closes or
  its own collective fails.
- **Never fall back silently.** If the gather fails, the request fails; running the replicated loop instead would
  issue a different number of collectives and desynchronise the peer.
- **The spike's refusal.** `error.IndexerSplitNotWired` is returned before the block loop and before any collective
  when a chunk is eligible. Both ranks reach it at the same layer (eligibility is rank-invariant), so neither hangs:
  rank 1's `lanes` prints `follow_refused` and takes the next frame (`refused`; the error is not in `broken`), rank 0's
  request fails with the explanation in `native.explain`, naming `TF_DS_IDX_SPLIT`, and the pair stays up for a
  shorter prompt. This is the safe spike behaviour: an eligible chunk is never served a selection that is missing the
  peer's rows.

### 2.8 The spike's code

`indexer_split.zig` (std only, host-testable):

| Function | Purpose |
|---|---|
| `planChunks(gpa, tokens, threshold)` / `planChunksWith(gpa, tokens, rules)` | the served chunk boundaries and, per chunk, whether its end crosses the threshold |
| `partitionRows(n, block_rows)` | the two ranks' row ranges, block-aligned, min-max balanced |
| `blockRows(n, n_comp)` | the engine's `rb` formula, for tests |
| `splitOf(request)` | the full eligibility (`enable`, world, keyed, threshold, ≥2 blocks, buffer fit) and the ranges |
| `key_elems`, `default_min_comp`, `chunk_rows` | the engine constants it must agree with |

Wired in the spike: `prompt.idx_split` (`TF_DS_IDX_SPLIT`, default false) and `prompt.idx_split_min_comp` (65,536),
set once in `model.open`; the plan in `prompt.indexer`; `coll.Phase.prompt_idx`; ` idx_split=1` in the handshake's
plan text when on; `native.explain`'s refusal message. Left for the next step: the `allGather` and `copyRows` calls
(the `TODO(indexer-split)` in `prompt.zig`), the block loop restricted to `plan.rows[rank]`, and a per-layer
selection-digest check.

## 3. What must be measured on the pair

### 3.1 What decides whether this is worth keeping

1. **The indexer's share of prefill wall time** at 8K, 128K and 1M, switch off. If the keyed indexer is not a
   material part of the read, halving it cannot pay for 18 gathers a chunk. This is the riskiest assumption; the
   spike alone cannot answer it.
2. **The gather's cost** at the same depths: one call per eligible layer per chunk, count/size above. The device-slot
   path should be ~1-2 ms a call; tcp_host is a host-staged call and was measured at ~5.5 ms in the decode path.
3. **The win**: prompt reading token rate at 8K (no split; a no-regression check), 128K and 1M (split), and the
   equality checks in §2.6.
4. **Memory**: no new buffers, so only the usual per-rank peak check (`serve_idle`).

Expected order of magnitude at 1M: 489 chunks, 63 replicated and 426 split, 18 keyed layers → 7,668 gathers, each
2-4 MiB a rank (≈60 GB of link traffic, plus per-call cost). The saved work is half of 18 layers' score/selection
passes. Whether that is a win is exactly what (1) and (2) decide.

### 3.2 Commands (spike: what can be run now)

Deploy the worktree as usual (`tools/dsv41-hip/deploy_rank0.sh --native`, one commit on both boxes), then set
`IDX_SPLIT=1` in `tools/dsv41-hip/serve.conf` on both boxes (or in the `TF_SERVE_CONF` file both read) and start:

```sh
# baseline: IDX_SPLIT empty (the default), then the switch on; both ranks read the same serve.conf
tools/dsv41-hip/first_light.sh up
```

Fixed prompts (the same bytes in every run; a UUID or a fresh slice defeats the comparison):

```sh
# one deterministic request body a depth, from the same corpus, written once
python3 - <<'PY'
import json, os
corpus = []
for root, _, files in sorted(os.walk("zig/src")):
    for f in sorted(files):
        if f.endswith(".zig"):
            corpus.append(open(os.path.join(root, f), encoding="utf-8", errors="replace").read())
text = "\n".join(corpus)
task = "\n\nIgnore the code above. Write a Python class implementing an LRU cache with get/put in O(1), with type hints and one usage example."
for tokens in (8192, 131072, 1048576):
    chars = int(tokens * 3.1)
    body = {"model": "dsv41", "messages": [{"role": "user", "content": "Here is part of a codebase for context:\n\n```zig\n" + text[:chars] + "\n```\n" + task}],
            "max_tokens": 64, "temperature": 0, "stream": False}
    json.dump(body, open(f"/tmp/idxsplit-{tokens}.json", "w"))
PY

# one depth, hashed reply and the server's prompt-logits digest (on node0; from node1: http://node0:18080)
for t in 8192 131072 1048576; do
  curl -sS -H 'Content-Type: application/json' --data @/tmp/idxsplit-$t.json http://127.0.0.1:18080/v1/chat/completions \
    | python3 -c 'import hashlib,json,sys; r=json.load(sys.stdin); c=r["choices"][0]["message"]["content"]; print(r["usage"], hashlib.sha256(c.encode()).hexdigest())'
done
```

With `TF_DS_LOGITS_SHA=1` (serve.conf `LOGITS_SHA=1`), each prompt leaves one line in `RUN/rank0.log`:

```sh
grep '"prompt_logits"' ~/tfp/run/serve/*/rank0.log | sort
```

The spike's expected results:

- 8K: identical `prompt_logits` digests and reply hashes with `IDX_SPLIT` empty and `=1`; every chunk is below the
  threshold, so the replicated loop runs (a no-regression check).
- 128K (131,072 tokens): with `=1` the request is **refused** at its last chunk (`IndexerSplitNotWired`, HTTP error,
  the explanation names `TF_DS_IDX_SPLIT`); that refusal is the eligibility check firing. Use 127,999 tokens for an
  "on, below threshold" control if a passing 128K read is wanted.
- 1M: with `=1` the request is refused at the first chunk whose end reaches 131,072. It cannot measure the win until
  the gather is wired.

### 3.3 Commands (after the gather is wired)

1. Start with `IDX_SPLIT=` empty; run the three depths once each (cold prompt cache: a fresh server start with
   `PROMPT_DISK_GIB=0`, serve.conf's default, so no kept state is restored), record `prompt_logits` digests, reply
   hashes and prefill tok/s (`ctx_sweep.py` or the curl above; `prompt_reading` is `prompt_tokens / TTFT`).
2. Stop, set `IDX_SPLIT=1` in serve.conf, start, run the same three bodies. Compare, in this order:
   `grep '"prompt_logits"'` digests byte for byte; reply token hashes; then prefill tok/s.
3. If any digest differs, stop: a selection difference is a correctness bug, not a tuning result. The next diagnostic
   is the per-layer `ch.cidx` digest dump of §2.6.
4. Only then measure: 8K no-regression, 128K, 1M cold reads, two runs each, with `TF_LANES_FROZEN_TIMING=1` and the
   pair otherwise idle (`serve_idle`'s checks, one run at a time).

## 4. Risks and unknowns

- **Riskiest assumption: the indexer is a material share of prompt reading on this pair.** The reference measured on a
  two-DGX-Spark pair; our USB4 link and gfx1151 are different. The spike cannot measure the share because it refuses
  eligible chunks. Unknown until the gather is wired.
- **The 65,536-key threshold is the reference's.** The gather's per-call cost on our transports (tcp_host's host
  staging vs the proxy slot) may move the crossover; it is one constant (`idx_split_min_comp`) if measurement says so.
- **`ops.topkI64`'s tie-breaking** is a black box (a HIP kernel with one workgroup a row). Row invariance is asserted
  by the kernel's structure, but only the pair's per-layer digest can prove no hidden cross-row state.
- **The proxy slot's exact path** at 4,198,400 B is just under the 4,456,448 B default; a lowered `TF_COLL_SLOT_KIB`
  (or `TF_COLL_SLOTS` pressure) sends the gather through tcp_host. Both move the same bytes; which one a run used is
  visible in `TF_DS_COLL_TIME`/the proxy's diagnostics. Unknown: the real per-call cost of each at this size.
- **The plan text change** (` idx_split=1`, only when on) makes a mixed old/new pair refuse at the handshake, as it
  already does for every served identity difference (`deploy=`, `conf=`). Off, the text is unchanged.
- **1M memory**: no new buffers; `ch.keys` already exists at 128 MiB. The gather's staging is the existing pinned
  allocation or slab. Not measured at 1M in the spike.
