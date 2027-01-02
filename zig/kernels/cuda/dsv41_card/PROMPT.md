# The card's kernels for a prompt chunk

Kernels and shared memory for prompt chunks of 1,024 to 2,048 rows whose layers 0 to 19 run on one NVIDIA card. The card does both
ranks' share of everything but the feed-forward part: the streams' mixes, Engram's projection and gate, attention and its index. Both
iGPUs do the router, the shared expert and the routed experts, on the x the card publishes, and the card adds their two partials. At
layer 20 the card runs the attention mix only and hands back. Layers 20 to 39 run on the iGPUs as without the card.

`README.md` has the kernels of a decode round. Several of them are used here too, with more rows.

| File | Kernels | Header |
|---|---|---|
| `fill_mix.cu` | residual state: the post, the mixes, the collapse, the norm | `fill.h` |
| `fill_gemm.cu` | the EXL3 linears, Engram's input rotation | `fill.h` |
| `fill_attn.cu` | attention, the compressor's pairs, the window ring | `fill.h` |
| `fill_link.cu` | the waits on the shared memory | `fill_link.h`, `../../dsv41_card_fill_slab.h` |

## A layer, in launch order

M = rows of the part, any 1 to 1,024. D = 5120, 64 heads of 512. All launches are on one stream. Every step reads what the ones before
it wrote.

1. `fill_mix` (np 1, 2) or `fill_mix0` (np 0): the pending partials into the streams, the mixes' dots, the collapse.
2. `fill_finish`: `pre`, `post`, `comb`; x, normed, and rotated for `wq_a` and `wkv` (and `comp_wkv`, `comp_wgate` in a source layer).
3. `fill_gemm` for those: outputs bf16, bf16 (, fp32, fp32).
4. `q_kv_norm`: q normed and rotated for `wq_b` (and `idx_wq_b`), the window rows into `kout` = `win`. `slots` is all -1: the ring is
   written by step 10, not here.
5. Source layers 2, 8, 14, with F = M / 2 pairs: `fill_compress` (the pairs' latents, the raw stores' last rows), `kv_store` in its
   ratio 1 form (d 512, F rows, `lat` stored), `rot_many` filled with `fill_rot_add`, `fill_gemm {idx_wk}`, `kv_store` (d 128).
6. Index layers 2, 8, 14: `fill_gemm {idx_wq_b}`, `rope_qd`, `index_wts`.
7. For each block of at most 256 rows (`fill_index_rows`): `index_score_t2`, `index_select`. A row with fewer than 512 keys gets -1
   behind them. With at most 512 keys `iota_vis` replaces steps 6 and 7.
8. `fill_gemm {wq_b}`; its epilogue applies q's RoPE.
9. `fill_attn`: the output roped back and rotated for `wo_a`'s slices.
10. `fill_ring`: the ring's last rows. After `fill_attn`, which reads the rows before.
11. `fill_gemm {wo_a 0 .. 7}`, each with its part of `wo_b`'s rotation folded in.
12. `fill_gemm {wo_b's rank 0 half, rank 1 half}`: two fp32 partials `[M, D]`, the next `fill_mix`'s `g[0]`, `g[1]`.
13. `fill_mix` (np 2), `fill_finish`: the ffn site. `out` is the routed experts' input.

Engram layers 1 and 14, any time after the ranks' hash rows are there: `fill_engram_rot`, then `fill_gemm {engram.wkv}` (K 6144, rank
0's columns first, N 25600). Then in step 1's place `engram_gate` (np 2: one launch posts and gates) and `fill_mix0`. The chunk's first
streams: `embed_init` with `emb` = the rows and `ids` = 0 .. M - 1, then `fill_mix0`.

`hc_post`, `embed_init`, `engram_gate`, `q_kv_norm`, `kv_store`, `rope_qd`, `index_*` and `rot_many` take any M. The limit of 16 rows in
some of their host checks is the decode round's.

## What the results depend on

No result depends on how a chunk is cut. A row's bits come from its own inputs, every sum's order is fixed by the model's dimensions,
and rows are computed the same way in any tile. (A cut at a source layer is at an even position.)

Against the iGPUs' prompt kernels, from the same inputs:

- Equal: the posted streams, the collapse, RoPE and its inverse, the input rotations, the FP4 and FP8 codes, the compressor's rotations
  and stores, the mixes' partial dots.
- Nearly: `pre`, `post`, `comb`, the norms. The order of the sums is the same, but gfx1151's `v_exp_f32` and `v_sqrt_f32` are not this
  card's.
- Not equal: every linear, attention, the index's scores and head weights. gfx1151's WMMA does not round its fp32 sums to nearest. The
  order of the steps is the iGPU's all the same.

So a prompt read here and one read on the iGPUs agree within the kernels' error bounds, never in every bit.

## The arguments

- `fill_mix`: `y = bf16(g[0] + g[1])` (np 1: `g[0]`), `xo[s] = bf16(post[s] y + sum_j comb[j][s] x[j])`,
  `out = bf16(sum_j pre_in[j] xo[j])`, not yet normed. `part` gets the 24 mixes' dots and the sum of squares of each 512 columns of `xo`.
  `fill_mix0`: the same with nothing pending, `out` and `part` of `x` itself; `g`, `xo`, `post`, `comb` are not read. `xo` may be `x`.
  `x` and `g` may be host memory: each value is read once. Alignment in bytes: 16 for `g`, `fn`; 8 for `x`, `xo`, `out`; 4 for the rest.
- `fill_finish` overwrites the `post` and `comb` the mix read. `pre_out` is not the mix's `pre_in`.
- `fill_gemm`: `y = H128(xh W) / sqrt(128) * svh`. The struct is `dense.h`'s, with SK 1; `Z`, counters, `bias` and `discard` are unused. The
  RoPE and next-rotation folds are `glinear`'s.
  - `wq_b`: `y [M, 32768]`, `rhd` 512, `rrd` 64.
  - `wo_a`, slice g: `xh = attn.xh + g M 8192` bytes, `ldx` 4096, `rsuh` = `wo_b`'s suh, `ldr` 8192, `roff` 1024 g. `y` is written too.
  - `wo_b`, half r: `xh + r 8192` bytes, `ldx` 8192, K 4096, `T + r * 256 * stride_k` words, `K_whole` 8192, `y = at + r M D` floats.
- `fill_engram_rot`: `x` may be host memory. `x`, `suh`, `xh` 8-byte aligned.
- `fill_compress`: pair g is rows 2 g and 2 g + 1. `lat[g] = bf16(sum kv softmax(gate))`. The raw rows go to position % `raw_rows`. `start` and
  M are even. All 16-byte aligned, `lat` 8.
- `fill_attn`: positions below max(`floor`, 0) are missing keys. A window key at or past `start` is read from `win`, an earlier one from the
  ring. Slice g = h / 8 of the output is at `xh + g M 8192` bytes, row r at 4096 values.
- `fill_ring`: the last min(M, `ring_size`) rows of `win`, to position % `ring_size`.

## The shared memory

A mapping of its own beside the decode rounds' slab. `../../dsv41_card_fill_slab.h` and `card/fill_slab.zig` hold the same layout.

A chunk has two or three parts, each at most 1,024 rows, starting at multiples of 128 of the chunk's rows. Every region but `back` is
indexed by the chunk's row, so no two parts share a byte. The parts go through a layer in order: 0, 1, 2 of layer l, then of layer l + 1.

| Region | Row | Rank 0: writer -> readers | Rank 1: writer -> readers |
|---|---|---|---|
| `xf` | bf16 [5120] | card -> iGPU take, link sender | link receiver -> iGPU take |
| `own1` | fp32 [5120] | link receiver -> card | iGPU give -> link sender |
| `back` | bf16 [4, 5120], fp32 [4] | card -> iGPU back, link sender | link receiver -> iGPU back |
| `eg1` | 2 layers of bf16 [3072] | link receiver -> card | host -> link sender |
| `own0` | fp32 [5120] | iGPU give -> card | not mapped |
| `eg0` | 2 layers of bf16 [3072] | host -> card | not mapped |
| `emb` | bf16 [5120] | host -> card | not mapped |

- `xf`: for layers 0 to 19 the experts' input, for layer 20 the x of its attention mix, for that layer's key store.
- `own0`, `own1`: each rank's partial (routed experts, then its half of the shared expert). The card adds them in that order in fp32.
- `back`: the streams after layer 20's attention mix posted layer 19 into them, and the `pre` that mix **read**, for the rows the decoder's
  layers run on, at most 128. The iGPUs run the mix again on these rows.
- `eg0`, `eg1`: Engram's input rows, each rank's 3,072 hash columns. Their projection would be four times the bytes over PCIe.

A flag is a u32 for each (region, part, layer), 64 bytes apart. It holds the epoch of the last chunk that raised it, and its one writer
is the region's writer. A writer stores data, fences, stores the flag. A reader loads the flag, fences, loads the data.

### Why a place may be used again from layer to layer

`xf`, `own0` and `own1` have one place a part for all layers. No further flag is needed:

- `xf[p]`, rank 0: the card writes layer l + 1 after it read `own0` and `own1` of (p, l). The iGPU raised `own0(p, l)` after its take of
  (p, l). `own1(p, l)` can be here only after rank 1 had all of `xf(p, l)`, so the link's senders were done with it, on both cables.
- `xf[p]`, rank 1: (p, l + 1) comes after the card read `own1(p, l)`, which rank 1's give sent after its take of (p, l).
- `own0[p]`: the iGPU writes (p, l + 1) after it took `xf(p, l + 1)`, which the card raises after it read `own0[p]` of l.
- `own1[p]`, rank 0: the receiver writes (p, l + 1) after rank 1 took `xf(p, l + 1)`: the same.
- `own1[p]`, rank 1: give writes (p, l + 1) after `xf(p, l + 1)` came, so `own1(p, l)` had arrived whole at rank 0.

Hence three rules for the launch order:

1. The card raises `xf(p, l)` only when no launch that reads `own0[p]` or `own1[p]` of l - 1 is still to run.
2. take's launch comes before give's of the same (p, l) on one iGPU stream, and give reads no `xf`.
3. Nobody reads `xf`, `own0` or `own1` of an earlier layer.

A new chunk is published only when nothing of the one before touches the memory. A chunk and a decode round never overlap.

### The link's order

A message holds back those behind it on its cable. So rank 1's Engram rows of layer 1 go before everything, and those of layer 14
before the partials of layer 8: there the card scores the index and the link is idle, six layers early.

### Waits and faults

As in a decode round, every wait ends after the slab's limit or at any fault line, and a fault is final. A wait's time counts from its
kernel's start: with the chunk before still on layers 20 to 39 the card's first waits also include those. The host carries a fault of
one slab into the other, so that the waits there end too.
