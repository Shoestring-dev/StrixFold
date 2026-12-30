# The card's kernels for a decode round

CUDA kernels for one NVIDIA card that does the work of a DeepSeek-V4.1 decode round that is not the routed experts:
the residual state, attention and its index, the router, the shared expert, the Engram gate and the head. A round has
1 to 16 rows. The card does both ranks' share, so nothing here is split by rank or exchanged.

`PROMPT.md` has the kernels for long prompts.

This page holds what a launcher has to know: the order of the launches, limits, alignment, scratch and what may overlap.
The headers hold the argument structs, the grids and the `*_ok` checks. How to build and test: `tools/dsv41-cuda/README.md`.

| File | Kernels | Header |
|---|---|---|
| `dense.cu`, `dense.cuh` | the EXL3 linears and their input rotation | `dense.h` |
| `mix.cu`, `mix.cuh` | residual state, norms, embedding, Engram gate | `mix_abi.h` |
| `attn.cu`, `attn.cuh` | attention, key/value stores, RoPE | `attn.h` |
| `index.cu` | the sparse attention's index | `index_abi.h` |
| `route.cu`, `route_gate.cuh`, `route_head.cuh`, `route_glue.cuh` | router, shared expert's activation, head, copies | `route.h` |
| `link.cu` | the shared host memory: waits, publishes, copies of the state | `link.h`, `../../dsv41_card_slab.h` |

## Rules for all of them

- Flags: `-O3 --fmad=false --ftz=false -std=c++20`. Fused operations are written out. sm_86 to sm_89 are built and tested.
- A kernel with an `*_args` struct takes that one struct by value. Device addresses are `uint64_t`.
- A row's result depends on that row's inputs only: not on how many rows a launch has, their order or the grid.
- Alignment is a requirement of every row. A misaligned vector access is a device fault, and that ends the CUDA context. The
  kernels do not check. The `*_ok` function beside a struct does, on the host: 0 means do not launch. It sees the arguments
  only: what the arrays hold (positions, slots, targets, `cblk`) and how long the buffers are is the caller's to get right.
- "Zero at rest": scratch zeroed once when it is allocated. Every completed launch leaves it zero.
- Two launches that may overlap in time need scratch and counters of their own. What they may share of a stream's state is in
  "Two launches at once".
- Take grids, splits and scratch sizes from the headers' functions. They may be retuned, the structs may not.

## Order in a layer

1. The site's entry (`hc_site`): the pending post, collapse, norm, rotated inputs, and this site's coefficients.
2. Attention:
   - `wq_a`, `wkv` (and `comp_wkv`, `comp_wgate` in a source layer)
   - `q_kv_norm`: q's norm and the rotated inputs of `wq_b` and `idx_wq_b`; the window KV goes to the ring
   - `wq_b` (and `idx_wq_b`); the linear's epilogue applies q's RoPE
   - in a source layer: `kv_store` on the compressor's projections, `idx_wk` on its `lat`, `kv_store` on that
   - in an index layer: `rope_qd` on `idx_wq_b`'s output, then the index
   - `attn_score`, `attn_value`, then `wo_a`, `wo_b`
3. The next site's entry, then the router, `w1` and `w3`, `swiglu_rot`, `w2`. The next post sums the partials.
4. After the last layer: `hc_row` with the final norm, the head's linear, then `head_argmax` or `head_topk`.

## Two launches at once

A round's rows may run as two groups, A and B, on two CUDA streams. A conversation cut by the boundary has its earlier positions
in A and its later ones in B. Both write the same rings and pools, so the caller has two things to keep:

- **B after A.** In every layer, B's `q_kv_norm` and `kv_store` start after A's `q_kv_norm` and all of A's `kv_store`s of that layer
  have ended (one event a layer). B's rows read what A's stored: window rows, the raw rows of a pair the boundary cuts, pool rows.
- **A undisturbed by B.** Nothing makes B wait for A's `attn_score` and `attn_value`, so B's stores may land before, between and
  after them. That is right only if they replace no row a row of A still reads:
  - Ring: `ring_size >= 128 + last - first`, where first and last are a stream's lowest and highest position **in all launches that
    may overlap**. For two groups that is the whole round, not one launch. The row at position p reads p - 127 to p, and a store at
    position q replaces q - `ring_size`.
  - Pool and index keys: a store's target is past every row that a row still reading can see. Position p sees its extent's first
    `(p + 1) / ratio` rows, and a later position's finished group lies past them. An open pair's target is the extent's last row,
    which no position may reach. The index reads no key that no row of its launch can see.

With 144 slots a stream may have 17 consecutive positions in flight. A round has at most 16, in any split into groups.
`tf_ds_card_attn_args_ok(a, span)` checks the ring's rule, with `span` = last - first + 1. It cannot see other launches: pass the
round's span, not the group's. The next round starts after both groups have ended.

## Dense linears (`dense.h`)

The argument structs are the HIP kit's (`../../hip/dsv41/abi.h`). Fill them with the helpers, which own the plan (K splits,
warps). Trellis words have the layout of `weights.zig`'s strips: int32 `[N / 128][K / 16][8 tiles][4 K2 words]`.

- `rot_many`: rows in fp16, bf16 or fp32 to rotated fp16 rows `xh [M, K]`.
- `glinear_k<K2>`: `xh` to `y`, with `svh`, bias, RoPE and the next layer's rotation folded in. K2 is half bits a weight: 8,
  10, 12, 16. At most 8 layers a launch, all of the kernel's K2.
- `glinear_pair_k<K2>` (10, 12): a group and, last in the args, the linear that reads the rows the group rotates (`wo_a` 0-7,
  then `wo_b`), in one launch. Only where `tf_ds_card_pair_ok` says so. `ctl` is int32 `[TF_DS_CARD_PAIR_CTL]`, zero at rest.

The folds of a layer, set on what the add helper returns:

- `bias` fp16 `[N]`.
- `rcos`, `rsin`, `rpos`, `rhd`, `rrd`: RoPE on the last `rrd` columns of every `rhd`-column head. Tables fp32 `[pos][rrd / 2]`, `rpos`
  int64 `[M]`. The outputs are rounded to bf16 first, so `y_dtype` must be BF16.
- `rsuh`, `rxh`, `ldr`, `roff`: `y` as stored, rotated into the next layer's input: `rxh[row * ldr + roff + col]`.

Both ranks' halves: join a split tensor before `strips()` and run one layer of the whole shape. The halves also work as two
layers of one launch. For a tensor split over K the caller then adds the two fp32 outputs.

Limits: K a multiple of 128 for `rot_many` and of 16 for the linears, N a multiple of 128. fp16 and bf16 rows are read 8 bytes
at a time, fp32 rows 16: `x`, `y`, `rxh`, `suh`, `svh` and `bias` start on such a boundary, and `ldx` (of `rot_many`), `ldy`,
`ldr` and `roff` are multiples of 4. A linear's `xh` and its row stride need 4 bytes, `T` 16. With RoPE, `rhd` and `rrd` are
multiples of 4. An add helper refuses a layer outside the shape and stride limits by making the grid negative, which the driver
rejects, and does the same when the launch has no room for one more. The `_ok` functions check everything, on the finished args.

Scratch: `Z`, fp32, `tf_ds_card_dense_z_floats()` of the launch, 128-byte aligned, no initial value. Counters: int32
`[N / 128]` a layer, zero at rest.

**The pair's hand-over.** The last layer's `xh` is what the others' folds write. Blocks take tickets, so every writer runs
before any reader waits, and a writer never waits. `ctl[0]` counts tickets, `ctl[1]` readers past their wait, `ctl[2 + split]`
the column blocks that are ready. A split waits for its own `K / SK / 128` blocks. Plain loads may read `xh` after the wait:

- Writer: rows stored, barrier, thread 0's fence, then its atomic add (a release pattern).
- Reader: thread 0's volatile load sees the count, then its fence (an acquire pattern), barrier, then the loads.

So every store of a split's rows precedes every load of them in the PTX model's causality order, whatever another block of the
same SM read from that sector before. The fence drops the SM's L1 lines on sm_86. `tools/dsv41-cuda/dense/litmus.cu` shows the
stale read that happens without it.

**Row invariance.** Every launch runs the same instructions for 16 rows. Rows past M repeat row M - 1 and are dropped.

## Residual state (`mix_abi.h`)

D = 5120, 4 streams, blocks of 256 threads.

- `hc_site`: a sublayer's whole entry in one launch, `hc_row` and `hc_coef` together (`xo` must not be `x`).
- `hc_row`: the critical path alone: the post, collapse with `pre_in`, RMSNorm, the input rotations.
- `hc_coef`: the rest: the mixes of the stored streams and the Sinkhorn (`pre_out`, `post`, `comb`).
- `hc_post`: the post alone, before an Engram layer.

`hc_site` gives the bits of `hc_row(a)` then `hc_coef(a)` with `x` = the streams `hc_row` left. The last post of a round and the
head's norm are one `hc_row` with `nw` = the final norm and `pre_in` = the last pre.

The post, when `np` > 0: `y = bf16(sum of the partials in fp32)`, `xo[s] = bf16(post[s] y + sum_j comb[j][s] x[j])`.

| np | Sum | Used for |
|---|---|---|
| 0 | none: the streams are `x`, and `xo` is not written | |
| 1 | g0 | |
| 2 | g0 + g1 | attention: rank 0's half, rank 1's half |
| 3 | (g0 + g1) + g2 | routed 0 + 1 added on the iGPU, shared 0, shared 1 |
| 4 | (g0 + g1) + (g2 + g3) | the pair's order: routed 0, shared 0, routed 1, shared 1 |

np 3 moves half the bytes over PCIe that np 4 does, in another order of addition.

Order. Launches of one row group on one stream, in program order, need nothing more. Otherwise, with events:

- `hc_coef` starts after its `hc_row` has ended: it reads the `xo` that writes, and overwrites the `post` and `comb` it reads.
- The next site (`hc_site`, `hc_row`, `hc_post`, `engram_gate` with np > 0) starts after `hc_coef` or `hc_site` has ended.
- `part` and `cnt` belong to one launch until it ends. Launches that may overlap each need their own, besides their own
  streams, post, comb, pre, out and rotations. With shared scratch they give wrong results without an error.

Alignment in bytes: 16 for `g`, `fn`, `qk`; 8 for `x`, `xo`, `h`, `kv`, `emb`, `ids`, `w`, `nw`, `out`, `tap`, `rot_s`; 4 for
`post`, `comb`, `pre`, `pre_in`, `pre_out`, `scale`, `base`, `part`, `cnt`; 2 for `rot_o`. Row strides (`tap_ld`, `xs`, `os`, `ld`) are
multiples of 4 elements, and at least a row's length.

Where it comes from: a port of the served HIP kernels (`aux_hc.hip` hc_finish, `coll.hip` collect_hc_mix_part and
collect_hc_row) without the exchange. Every sum has their order, so the streams, the mixes' partial dots and the sums of squares
have their bits. exp2 and sqrt are the card's own, where gfx1151's are each within an ulp.

## Attention (`attn.h`)

`attn_score`, then `attn_value`, take the same struct with the same values. The first scores the keys (128 window rows, then
the picks) in blocks of 32 and leaves each block's softmax in `scores`. The second weighs the blocks, sums the values, merges the
sink and stores the finished rows. The key blocks are fixed, so no launch shape can change a bit.

- `q` bf16 `[rows, heads, 512]`, heads a multiple of 32. `sink` fp32 `[heads]`. `scale` = 512^-0.5 as fp32.
- `ring` bf16 `[ring rows, 512]`: position p of row r's stream is at `p % ring_size + rbase[r]`. `q_kv_norm` stores all its
  positions before any row reads, and another group's may store while this one reads. How large that makes `ring_size`:
  "Two launches at once".
- `codes`, `scales`: the compressed pool, FP4 u8 `[N, 256]` and E4M3 u8 `[N, 32]`. `idx` int64 `[rows, n_idx]`, at most 512, -1
  for none; the pool row is `idx + cbase[r]`. With `n_idx` 0 none of them is read.
- `out` bf16 `[rows, heads, 512]`.
- Flag 1: the inverse RoPE of the last 64 values (`cos`, `sin` fp32 `[positions, 32]`, at `pos[r]`) in `out`, and `wo_a`'s input
  rotation of that row in `xh`, fp16: slice g = h / gh at `xh + g * rows * gh * 512`, its row r at `r * gh * 512`. `suh` is the
  slices' suh joined, `gh` = `wo_a`'s K / 512 = 8, a divisor of heads.
- Alignment in bytes: 16 for `q`, `ring`, `codes`, `scores`; 4 for `sink`; 8 for the other addresses but `scales`.

`q_kv_norm`: q's RMSNorm of `x` bf16 `[rows, 1280]` with `w` into `out` (0: not stored) and, from its rows, the rotated inputs of
`wq_b` (`h0`, `s0`) and `idx_wq_b` (`h1`, `s1`; `s1` 0: none). And the window KV: `y` bf16 `[rows, 512]`, RMSNorm with `wk`, RoPE of
the last 64 values, FP8 quantize-dequantize in blocks of 32, into `kout` (0: not stored) and ring row `slots[r]` (< 0: none). Every
address is 8-byte aligned, `xs` a multiple of 4 and at least 1280.

`kv_store`: the compressor's chain in one launch: at ratio 2 scatter, gather and compress2, then RMSNorm, RoPE, FP4 store.

- Ratio 1 (flag 2 clear): `kv` bf16 `[rows, d]`.
- Ratio 2 (flag 2): `kv`, `gate` fp32 `[rows, d]`. `raw_kv`, `raw_score` fp32 `[raw rows, d]` get this launch's rows at `rslot[r]`. A
  row's group is raw rows `gi[2 r]`, `gi[2 r + 1]`, as after every row's store.
- `lat` bf16 `[rows, d]`: the normed row before RoPE (0: not stored). `codes` u8 `[N, d / 2]`: byte j has element j low, j + d / 2
  high. d = 512 has scale blocks of 16 in E4M3 (the pool), d = 128 blocks of 32 with a power-of-two exponent (the index keys).
- Every row writes its target, a row whose pair is still open too. Send those to a row no position of the stream can see, as
  `round.zig`'s setGlue does: the extent's last, `end / 2 - 1`. It lies past every group because an extent is the request's
  tokens + a round's rows + 2 or more (`lanes.zig` fillStart). Several rows may write that row at once: its bytes mean nothing.
- Alignment in bytes: 16 for the fp32 rows (`kv` and `gate` at ratio 2, `raw_kv`, `raw_score`), 4 for `codes`, 8 for the others but
  `scales`.
- Targets that are seen are distinct. A stream's positions in one launch, with the partner before the first, must be distinct
  modulo its raw ring's 64 rows.

`rope_qd`: the indexer's query: RoPE of the last 64 values, then FP4 quantize-dequantize in blocks of 32. `out == x` is allowed.

`rope_heads`: field for field the HIP kit's. The order above does not need it, because each RoPE is folded into a neighbour. It reads
16 bytes at a time: `x` starts on such a boundary, `hd` and `rd` are multiples of 8.

## The index (`index_abi.h`)

nb = bucket / ratio keys a row at most, `vis[r]` of them visible, k = 512, a pool of 2048 blocks of 8. One card holds all keys and
scores every row, so there is no exchange, no merge and no int64 key.

| Case | Launches |
|---|---|
| nb <= 512, layer other than 20 | `iota_vis` (no q, no scores) |
| layer < 20 | `index_score`, `index_select` |
| layer 20 | `index_score` with `bmax`, `index_select` with `pool`: top-k and the candidate pool in one launch |
| layer > 20, nb > 16384 | `index_cand` on layer 20's pool, `index_select` with `cblk` |
| layer > 20, nb <= 16384 | `index_score`, `index_select` (the pool holds every visible block) |

`index_score_t4`, `_t2` and `index_cand` take one struct. nt = ceil(n / 64). Row strides are whole tiles.

- `q` bf16 `[rows, 32, 128]`, 16-byte aligned: `rope_qd`'s output. Every scale from its least, 2^-126, is exact, up to blocks whose
  largest value is below 2^109. Larger ones set `err`.
- `k`, `ks`: FP4 codes u8 `[pool, 64]` (byte j: element j low, j + 64 high), E8M0 scales u8 `[pool, 4]`. `w` bf16 `[rows, 32]`.
- `vis` int64 `[rows]`. `base` int64 `[rows]`: each row's first pool row (0: base 0 for every row).
- `out` fp32 `[rows, 64 nt]`; for `index_cand` `[rows, 16384]`, slot j = key `cblk[r][j / 8] * 8 + j % 8`.
- `tmax` int32 `[rows, (nt + 3) & ~3]`, `bmax` int32 `[rows, 8 nt]` or 0: a tile's and a block's largest score as ordered bits
  (`x < 0 ? x ^ 0x7fffffff : x`, -0 as +0). `tmax` after a row's last visible tile, up to a multiple of 4, is INT32_MIN.
- `cblk`: for `index_cand` only, int32 `[rows, 2048]` block ids below ceil(n / 8), **ascending, each once, then -1 for none**, as
  `index_select` writes its `pool`. The selection keeps the order it is given: with other orders its ids are not ascending and ties do
  not go to the lower column, and a block given twice gives its ids twice. `tf_ds_card_index_ok` cannot see this.
- `err` int32 `[1]` or 0: set to 1 when a row's q is not a `rope_qd` output. Its scores then mean nothing. Never cleared.
- Alignment in bytes: 16 for `q`, `out` / `score`, `tmax`, `bmax`; 8 for `k`, `vis`, `base`, `index_select`'s `out`; 4 for `ks`,
  `cblk`, `err`, `pool`; 2 for `w`. Scores of keys below `vis[r]` are written; other slots of a tile that holds one
  are -inf; nothing else is written, and `index_select` reads no more.

`index_select`: a row a block of 1024 threads. Scores of visible keys must be finite: the newest block is pinned to +inf, as in
`aux.hip`'s block_max, so 2048 earlier blocks at +inf would push it out.

- `out` int64 `[rows, k]`: the k best visible keys' columns, ties to the lower column, ascending, then -1.
- `pool` 0, or int32 `[rows, 2048]` (needs `bmax`): the best blocks of 8, the newest visible key's block always one of them, ties to
  the lower block, ascending, -1 for none.

Launch geometry (`sms` is the card's SM count; any grid x >= 1 gives the same bits):

| Kernel | Block | Grid |
|---|---|---|
| `index_score_t2` | 128 | (min(2 sms, ceil(n / 256)), ceil(rows / rb)), rb 1 to 4: 1 for n <= 16384, 2 for n <= 65536, else 4 |
| `index_score_t4` | 256 | (min(sms, ceil(n / 512)), ceil(rows / rb)), rb 1 to 8: the same bits, for 8 rows and more |
| `index_cand` | 128 | (64, rows); `rb` is not read |
| `index_select` | 1024 | (pool ? 2 rows : rows) |
| `iota_vis(vis, out, nb)` | 256 | (ceil(nb / 256), rows) |
| `bf16_scale(in, out, count, s)` | 256 | (ceil(count / 256)) |
| `index_wts(x, xs, w, out, scale)` | 256 | (rows, 4) |

`rb` is the rows a block scores. Rows of one stream share the key loads: put them next to each other.

The arithmetic: `score[r, t] = sum_h relu(q[r, h] . k[base[r] + t]) w[r, h]`, 32 heads of 128 values. Both q and k are E2M1 values
times a power of two per 32 elements. In units of half the scale a value is one of 0, 1, 2, 3, 4, 6, 8, 12 with a sign, so 32
products add up to an integer below 2^13, which the tensor cores' signed byte product makes exactly. The four blocks then add
in fp32, exactly while their scales span less than about 2^10. The sum over the heads has the order of `tri_kernels.py`'s
_index_score. The selection is a radix select on the scores' ordered bits. Every step keeps columns in ascending order, so a
prefix sum over what is kept breaks ties and sorts the ids at once.

## Router, shared expert, head (`route.h`)

Row strides (`xs`, `ld`, `ldh`) are at least a row's length, `xs` a multiple of 8, `swiglu`'s of 4.

The router has two forms, both with ties to the lower id and weight `score / (sum + 1e-20) * scale`:

- `gate_route`: one launch. Its logits have the iGPUs' bits. `gate_parts` and `route_parts` are the same in two launches.
- `gate_logits`, then `route_parts` with `kc` 0 and `s` = `lg`: no scratch. Its logits do not have the iGPUs' bits. They are
  rounded at most 15 times in a row, those of `gate_route` 27.

`pick` int32 `[R, slots]`, `wts` fp32 `[R, slots]`: the first `topk` slots are a row's experts, best first. The others are
`(shared_id, 1.0)`. With slots = topk = 6 the routed slots are contiguous, which is what `exl3_experts.decode` takes. At least
`topk` experts of a row need a score + bias above -inf. Past them a pick repeats, as in `aux.hip`.

The shared expert's activation is `a = silu(min(g, limit)) * clamp(u, -limit, limit)` in fp32 (limit <= 0: no clamps).

- `swiglu_rot`: `h` fp16 = `w2`'s rotated input, with no bf16 rounding between. Width a multiple of 128. Width 2304 with both
  ranks' `suh` joined is both halves.
- `swiglu`: `h` bf16 = a, for a pack whose `w2` is dense. `suh` is 0.

`moe_add`: `o = (r0 + s0) + (r1 + s1)`, fp32 adds in that order, a null address left out, then bf16 unless the F32 flag is set.
`mix.cu`'s post does the same sums itself. This one is for a caller without a post, and for the tests.

The head, on logits fp32 `[R, ld]` with both vocabulary halves in one row:

- `head_argmax`: the first largest, a NaN never larger, 0 when `logits[r, 0]` is NaN.
- `head_topk`: `aux.head_topk`'s format (u64 flag, then `want` pairs of fp32 and uint32, an unused one (-inf, 0xffffffff)) for the
  whole row with global ids. The host merges it with world = 1. `first`: the row holds vocabulary index 0.
- `head_finite`: uint32 `[1]`, zero at rest: set when a logit is NaN or infinite, to 2^31 - (r * 2^17 + column) of the first such
  place in row order. Never cleared.

The copies and casts have `glue.hip`'s names, parameter lists, grids and blocks:

| Kernel | Block | Grid |
|---|---|---|
| `bf16_to_f32`, `f16_to_f32`, `f32_to_bf16` (in, out, count), `add2_bf16` (g0, g1, out, count) | 256 | ceil(count / 256) |
| `scatter_rows`, `gather_rows` | 256 | rows |
| `strided_copy` | 256 | outer |
| `copy_rows16`: 16-byte aligned, strides and length in units of 16 bytes | 256 | (ceil(n16 / 256), rows) |
| `argmax_rows`, `argmax_half` | 1024 | rows |
| `head_merge` | 32 | ceil(rows / 32) |
| `clock`: %globaltimer in ns | 32 | 1 |

Where they come from: `gate_route` and `gate_parts` have the arithmetic of `tri_kernels.py`'s _rowmm_parts and _route_parts, a
chunk sum in the order of Triton's gfx1151 code. `gate_logits` is adapted from ExLlamaV3 (see `THIRD_PARTY_NOTICES.md`).
`route_parts` and `swiglu*` are ports of `aux.hip`, `dense.hip` and `exl3.hip`. The copies are `dsv41_ops.cu`'s and `torch_ops/`'s.

## The link (`link.h`)

The card and the iGPU share host memory, the slab. `../../dsv41_card_slab.h` has its layout.

- `poll` waits for a flag, then copies its data in: the routed sum, or a group's Engram rows.
- `publish` copies out, then raises a flag: the router's input and choice, the taps, the head's output. Its parts go to places that
  do not overlap.
- `spans` is a list of copies without a flag, for a conversation's state. The host orders it: it waits for the stream before it
  touches the staging buffer again.

A group has at most `TF_DS_CARD_GROUP_ROWS` rows, a round `TF_DS_CARD_ROWS`. For rows the slab has no place for, `link.h`'s
builders return a struct of zeros, which the `_ok` functions refuse.

**No wait is without a limit.** A poll ends after `wait_ns` of %globaltimer from its own start, or when any writer's fault line is
set (seen at the latest `TF_DS_CARD_POLL_TURNS` loads of the flag later). Either way it writes the card's fault line, unless that is
taken: TIMEOUT or STOPPED, and the flag it had not got. It also sets the card's `failed` word. Every later poll and publish of both
streams then returns at once and touches neither data nor flags, so a queued round runs out in its compute time. `failed` is final.

The link state is `TF_DS_CARD_LINK_STATE_BYTES` on the card, one for both streams, zeroed when allocated. Two streams may expire
at the same time: the one that takes `failed`, by an atomic in the card's own memory, writes the line. No atomic goes to the slab.

A group's launches are on one stream. Two publishes of one group must not overlap, because they share a counter.
