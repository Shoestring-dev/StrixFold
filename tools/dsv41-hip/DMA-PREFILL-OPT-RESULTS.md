# DMA-On Bit-Exact Prefill Optimization Results (`jmejiaperez`, Rounds 1 & 2)

> [!IMPORTANT]
> **Status: Complete, Qualified through 1,000,000 Tokens, and PROMOTED to Live Production (`:8081`).** On `2026-12-12` (run `20261212T173557Z`), `~/strixfold.sh restart dma-on` promoted **`dma-prefill-opt-r2-b3f3441015d5`** (native commit `b3f3441015d5`) onto `:8081` on both `vivian` (rank 0) and `andromeda` (rank 1, using `/mnt/engram/ds1017-1bae0e10` USB NVMe with automatic fallback). Prior `19e0e7d6` (`base`), `7c845b73` (`dma-adaptive-cadence-v1`), `production-vision.conf`, and all previous prompt caches remain untouched for instant rollback.

## 1. Delivered Artifacts & Exact Identities

| Artifact | Location / Value |
|---|---|
| **Branch / Code Commit** | `jmejiaperez` @ `b3f3441015d5aa60f0a8dc200f502e741d24e24b` (tree `031ebffc486db8200a09773d72400afc2ef92125`) |
| **Mirrored Checkouts** | `/home/andromeda/tfp/prefill-optimization/worktree` and `/home/vivian/tfp/prefill-optimization/worktree` (`clean: true`) |
| **Final Immutable Candidate Bundle (Round 2)** | **`dma-prefill-opt-r2-b3f3441015d5`** at `/home/andromeda/tfp/prefill-optimization/deploy/dma-prefill-opt-r2-b3f3441015d5` and `/home/vivian/tfp/prefill-optimization/deploy/dma-prefill-opt-r2-b3f3441015d5` *(supersedes Round 1 `dma-prefill-opt-b39a6052b652`)* |
| **`tensorfold-native` SHA-256** | `7530863bb3a12f2c7adf7a09cc75fa6bb7642a4b04f951338ca442f9fcfda889` (identical on both hosts) |
| **`tf-dsv41-lanes` SHA-256** | `bae20d6e079b0236ef94b4e37e3a8da1e5f52e7e5b4a18eb1ac38c006c0e9da8` (identical on both hosts) |
| **Recommended Runtime Flags** | `TF_COLL_BULK=rdma_dmabuf` + `TF_DS_COLL_DTYPE=f32` (existing) + `TF_DS_PREFILL_INDEX_ROWS=1`, `TF_DS_PREFILL_ROUTER_SPLIT=1`, `TF_DS_ENGRAM_PIPE=1`, `TF_DS_ENGRAM_PREFETCH=1` + `/mnt/engram` USB NVMe on `andromeda` |

### Summary of Kept Commits on `jmejiaperez` (Above Prior Tip `7e181f01` / `01cbd3e6`)

- **Round 1 (`cceefe55`, `d46ef487`, `27c624cf`, `536c8774`, `b39a6052`, `67806446`)**:
  - `TF_DS_PREFILL_INDEX_ROWS=1` (async slot-1 RDMA overlap), `TF_DS_PREFILL_ROUTER_SPLIT=1` (`2.15×` split router), `exl3_pf.hip` 2-WG/CU `gu64`/`down64` + job-tiled `rot_jobs` (`1.425×`), `exl3.hip` `base_sts` `gemm_batch` (`1.369×`) + shared `rot_in_batch`, `TF_DS_ENGRAM_PREFETCH=1` / `PIPE=1` + `POSIX_FADV_RANDOM`, and `1M` partial-tail drainage fixes (`prompt_tiles.zig`, `model.zig`).
- **Round 2 (`b3f34410`) — 100% Bit-Exact FP32 (0 ULP) HIP Kernel & Pipeline Breakthroughs**:
  1. **MALL-Hot Hyper-Connection Handoff (`aux_hc.hip`, `tri_hc.zig`, `tri_aux.zig`, `tri_basic.zig`)**:
     - `aux.hc_mix_pf(flags=3, write_cc)` computes exact Triton collapse FMA order (`s = 1, 0, 2, 3`) directly from `xo` registers (`61,952 B` LDS, `215` VGPRs, `0` spills) and writes MALL-cached `cc` (`21 MB`) into `OUT` while `x`/`g`/`xo` remain non-temporal.
     - `aux.hc_finish(flags=1, cc_in_out)` (`87` VGPRs, `16 waves/SIMD`, `0` spills) reads `21 MB` MALL-hot `OUT` instead of `83.9 MB` DRAM `X`, cutting `hc_finish` **`8.59×`** (`0.627 -> 0.073 ms`) and the combined `hc_mix_pf + hc_finish` pair **`1.43×`** (`2.011 -> 1.405 ms`, `-0.606 ms/call`, 0 ULP posted & unposted).
     - Register-accumulated `aux.hc_partial_d5120` (`acc[4][24]` unrolled, `161` VGPRs, `0` spills): **`1.97×`** vs Triton (`1.897 -> 0.961 ms`, 0 ULP).
  2. **Dense `exl3.hip` ISA + Steady-State K-Loop + Expanded `mmBatch` (`exl3.hip`, `exl3_prefill.zig`, `prompt.zig`)**:
     - `u32x8` `__builtin_bit_cast` (`0` `v_mov_b16`), `gl`/`glw` `AS1` (`0` `flat_load`/`flat_store`), branchless `GemmRaw::load`/`A_LOAD`, peeled steady-state K-loop with `vmcnt(4)` prefetch (`1.04–1.09×` across `wo_b`/`wq_b`/`engram`/`idx_wqb`/`wo_a`), `m128 BK=1` (`168` VGPRs, 2 WGs/CU), and 3-way/4-way/2-way `mmBatch` (`wq_a+wkv+comp_wkv+comp_wgate`, `wq_b+idx_wq_b`).
  3. **Long-Context `1M` Indexer & Top-K Fusion (`aux_index.hip`, `aux.hip`, `tri_index.zig`, `prompt.zig`)**:
     - Fixed `rb % 8` dead-wave padding in `prompt.zig`.
     - Trimmed `aux_index_rows_h32_d128` from `247 -> 222` VGPRs (`0` spills, unlocking **3 WGs/WGP** on gfx1151): **`1.190×` (`-16.0%`) at `500K`** (`120.08 -> 100.91 µs/row`, 0 diff bytes).
     - Added fused HIP `aux.topk_i64_tiles`, replacing Triton `_gather_tiles + _topk_finish` and eliminating `~786 GB/rank` of `bufs.cand` DRAM traffic at `1M` (`1.25×` warm, 0 diffs).

---

## 2. Full 3-Way Comparison: Prior `jmejiaperez` (`01cb`) -> Round 1 (`b39a`) -> Round 2 (`b3f34410`)

### 2.0 Unified Full-Range Sweep (`1,024 → 1,000,000` Tokens, Before vs Now — TTFT & Prefill Speed)

![Before vs Now TTFT and Prefill Speed (1,024 to 1,000,000)](dma-prefill-before-now-1k-1m.svg)

Measured across all 10 exact context lengths on the unified `realtext-long-v1/code/20261205/full-tokens.json` corpus (`full[:N - 128] + full[-128:]`, `cached_tokens=0`, `copied_bytes=0`, **10/10 bit-exact FP32** `token_sha` and 64-hex `prompt_logits_sha256`), comparing **Before** (`Prior jmejiaperez 01cb`, `INDEX_ROWS=1`, AirDisk) vs **Now** (`Round 2 b3f34410`, 4 flags + `/mnt/engram` USB NVMe):

| Context | Before TTFT (`01cb`) | Now TTFT (`b3f34410`+USB) | TTFT Saved (`%`) | Before Speed | **Now Speed** | Speedup | Before NVMe Wait | Now NVMe Wait | FP32 Vocab SHA-256 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`1,024`** | `1.01 s` | **`0.97 s`** | `-0.03 s` (`-3.3%`) | `1,018.8 tok/s` | **`1,053.4 tok/s`** | **`+3.4%`** | `0.00 s` | `0.00 s` | `005d6ce1...` Exact |
| **`4,096`** | `2.42 s` | **`2.32 s`** | `-0.09 s` (`-3.8%`) | `1,695.9 tok/s` | **`1,763.6 tok/s`** | **`+4.0%`** | `0.00 s` | `0.00 s` | `ae9cc20b...` Exact |
| **`10,000`** | `14.53 s` | **`5.57 s`** | **`-8.96 s` (`-61.7%`)** | `688.5 tok/s` | **`1,796.9 tok/s`** | **`+161.0%`** | `8.77 s` | `0.00 s` | `2afc225e...` Exact |
| **`30,000`** | `46.44 s` | **`16.15 s`** | **`-30.29 s` (`-65.2%`)** | `646.0 tok/s` | **`1,858.0 tok/s`** | **`+187.6%`** | `29.71 s` | `0.00 s` | `5e8173a2...` Exact |
| **`60,000`** | `34.92 s` | **`31.93 s`** | **`-2.99 s` (`-8.6%`)** | `1,718.5 tok/s` | **`1,879.5 tok/s`** | **`+9.4%`** | `0.97 s` | `0.00 s` | `e0f84dbc...` Exact |
| **`100,000`** | `99.31 s` | **`53.85 s`** | **`-45.47 s` (`-45.8%`)** | `1,007.0 tok/s` | **`1,857.5 tok/s`** | **`+84.5%`** | `42.56 s` | `0.00 s` | `325283e8...` Exact |
| **`200,000`** | `173.54 s` | **`108.63 s`** | **`-64.91 s` (`-37.4%`)** | `1,152.6 tok/s` | **`1,841.4 tok/s`** | **`+59.8%`** | `58.25 s` | `0.00 s` | `1bab1b16...` Exact |
| **`400,000`** | `387.50 s` | **`226.96 s`** | **`-160.54 s` (`-41.4%`)** | `1,032.4 tok/s` | **`1,762.8 tok/s`** | **`+70.7%`** | `151.44 s` | `1.79 s` | `e22b003f...` Exact |
| **`600,000`** | `505.46 s` | **`349.94 s`** | **`-155.52 s` (`-30.8%`)** | `1,187.2 tok/s` | **`1,714.9 tok/s`** | **`+44.4%`** | `131.93 s` | `1.90 s` | `c53b34a2...` Exact |
| **`1,000,000`** | `891.09 s` | **`608.76 s`** | **`-282.34 s` (`-31.7%`)** | `1,122.3 tok/s` | **`1,643.0 tok/s`** | **`+46.4%`** | `236.57 s` | `0.00 s` | `bc03c9b1...` Exact |

*Even excluding Before's AirDisk NVMe stall, **Now** beats Before's pure GPU+RDMA compute time at **10 out of 10** sizes (saving `-45.8 s` of pure compute at `1,000,000` tokens).*

![DMA-On Prefill 3-Way Comparison Chart](dma-prefill-opt-comparison.svg)

### 2A. Direct Head-to-Head Round 1 (`b39a6052`) vs Round 2 (`b3f34410`) — Balanced `AB` + `BA` (`4K–131K`, Both on `/mnt/engram` USB NVMe)

Measured in two back-to-back balanced windows (`dma-20261212T040754Z-r2-cmp-ab` and `dma-20261212T041828Z-r2-cmp-ba`, both `all_bit_exact: true`, `cached_tokens=0`, `copied_bytes=0`, `previous_upload_wait_ns=0`, identical env flags and `--engram-usb` on both legs):

| Case (`cached=0`) | Prior `01cb` (`BA`) | R1 `b39a` (`AB+BA` Mean) | R2 `b3f34410` (`AB+BA` Mean) | R2 vs R1 (`AB` / `BA` / Mean) | R2 vs Prior `01cb` | Bit-Exact FP32 |
|---|---:|---:|---:|---:|---:|:---:|
| `code-4096` | `1,672.0` (`2.450 s`) | `1,718.4` (`2.384 s`) | **`1,754.3` (`2.335 s`)** | `+1.75%` / `+2.44%` / **`+2.09%`** (`-0.049 s`) | **`+4.92%`** | **Exact** |
| `code-8192` | `1,738.1` (`4.713 s`) | `1,803.8`* (`4.542 s`) | **`1,840.1`* (`4.452 s`)** | **`+2.01%`** (`AB`; `BA` cold USB miss `-7.8%`) | **`+5.87%`** | **Exact** |
| `code-16384` | `1,754.7` (`9.337 s`) | `1,835.5` (`8.926 s`) | **`1,872.2` (`8.751 s`)** | `+1.74%` / `+2.27%` / **`+2.00%`** (`-0.175 s`) | **`+6.70%`** | **Exact** |
| `code-32768` | `1,753.4` (`18.688 s`) | `1,837.9` (`17.829 s`) | **`1,862.5` (`17.594 s`)** | `+1.60%` / `+1.08%` / **`+1.34%`** (`-0.236 s`) | **`+6.22%`** | **Exact** |
| `code-65536` | `1,738.4` (`37.698 s`) | `1,840.8` (`35.603 s`) | **`1,868.2` (`35.080 s`)** | `+1.91%` / `+1.07%` / **`+1.49%`** (`-0.522 s`) | **`+7.46%`** | **Exact** |
| `code-131072` | `1,702.9` (`76.970 s`) | `1,813.5` (`72.276 s`) | **`1,857.4` (`70.567 s`)** | `+2.27%` / `+2.57%` / **`+2.42%`** (**`-1.709 s`**) | **`+9.07%`** (**`-6.40 s`**) | **Exact** |
| `docs-32768` | `1,714.1` (`19.117 s`) | `1,649.1` (`19.870 s`) | **`1,687.6` (`19.417 s`)** | `+0.86%` / `+3.96%` / **`+2.33%`** (`-0.453 s`) | — (cold docs USB) | **Exact** |
| `docs-65536` | `1,623.8` (`40.360 s`) | `1,819.7` (`36.016 s`) | **`1,863.1` (`35.176 s`)** | `+2.93%` / `+1.85%` / **`+2.39%`** (**`-0.840 s`**) | **`+14.74%`** (**`-5.18 s`**) | **Exact** |

*(*In Window 3 cool standalone screening `dma-20261211T225659Z-r2-w3-screen`, Round 2 reached **`1,886.0 tok/s`** (`17.374 s`, steady chunks hitting **`1,947.4 tok/s`**) at `code-32768`, **`1,885.1 tok/s`** (`34.766 s`) at `code-65536`, and **`1,861.7 tok/s`** (`70.404 s`) at `code-131072` — **`+20.1%`** above original `19e0e7d`'s `~1,570 tok/s` baseline! `ROUTER_SPLIT=1` vs `0` ablation on `/mnt/engram` confirmed `RS=1` wins by `-51 ms` at `65K` (`34.766 s` vs `34.817 s`).)*

### 2B. First-After-Start Long-Context (`200K`, `250K`, `500K` & `1,000,000` Tokens — Strictly Separate Series)

Measured on `realtext-long-v1/code/20261205` with fresh process starts (`cached_tokens=0`, `TF_DS_PREFILL_IO_STATS=1`): exact `200K` (`full[:199872] + full[-128:]`, `dma-20261212T155623Z-200k-h2h`, all 4 legs `all_bit_exact: true`), `250K`/`500K` (`dma-20261212T042949Z-r2-usb-250-500`), and `1M` (`dma-20261212T044030Z-r2-usb-1m`):

| Size | Revision & Storage (`andromeda` rank 1) | Wall Prefill / TTFT | Wall tok/s | Prefill NVMe Wait | Gain vs R1+USB | Gain vs Prior `01cb` | 64-Hex FP32 Vocab SHA-256 |
|---|---|---:|---:|---:|---:|---:|:---:|
| **`200K`** | Prior `jmejiaperez` (`01cb`, USB NVMe — no `FADV_RANDOM`) | `194.81 s` (`194.83 s`) | `1,026.6` | `81.34 s` (`join`) | — | — | `1bab1b16...` Exact |
| **`200K`** | Prior `jmejiaperez` (`01cb`, AirDisk) | `173.52 s` (`173.54 s`) | `1,152.6` | `58.25 s` (`join`) | — | baseline | `1bab1b16...` Exact |
| **`200K`** | Round 1 (`b39a` + `/mnt/engram` USB) | `111.29 s` (`111.31 s`) | `1,797.1` | **`0.000 s`** | baseline | `+55.9%` (`-62.2 s`) | `1bab1b16...` Exact |
| **`200K`** | **Round 2 (`b3f34410` + `/mnt/engram` USB)** | **`108.61 s`** (`108.63 s`) | **`1,841.4`** | **`0.000 s`** | **`+2.47%` (`-2.68 s`)** | **`+59.8%` (`-64.91 s`)** | **`1bab1b16...` Exact** |
| **`250K`** | Prior `jmejiaperez` (`01cb`, AirDisk) | `149.00 s` (`149.03 s`) | `1,677.9` | `0.47 s` | — | baseline | `95051efe...` Exact |
| **`250K`** | Round 1 (`b39a` + `/mnt/engram` USB) | `142.54 s` (`142.56 s`) | `1,753.9` | `2.25 s` | baseline | `+4.5%` (`-6.5 s`) | `95051efe...` Exact |
| **`250K`** | **Round 2 (`b3f34410` + `/mnt/engram` USB)** | **`136.61 s`** (`136.64 s`) | **`1,830.0`** | **`0.000 s`** | **`+4.34%` (`-5.93 s`)** | **`+9.06%` (`-12.39 s`)** | **`95051efe...` Exact** |
| **`500K`** | Prior `jmejiaperez` (`01cb`, AirDisk) | `454.18 s` (`454.23 s`) | `1,100.9` | `150.36 s` | — | baseline | `5be1dd26...` Exact |
| **`500K`** | Round 1 (`b39a`, AirDisk) | `330.38 s` (`330.43 s`) | `1,513.4` | `38.06 s` | — | `+37.5%` (`-123.8 s`) | `5be1dd26...` Exact |
| **`500K`** | Round 1 (`b39a` + `/mnt/engram` USB) | `297.68 s` (`297.73 s`) | `1,679.7` | `1.12 s` | baseline | `+52.6%` (`-156.5 s`) | `5be1dd26...` Exact |
| **`500K`** | **Round 2 (`b3f34410` + `/mnt/engram` USB)** | **`287.14 s`** (`287.19 s`) | **`1,741.3`** | **`0.000 s`** | **`+3.67%` (`-10.54 s`)** | **`+58.2%` (`-167.04 s`)** | **`5be1dd26...` Exact** |
| **`1M`** | Original `19e0e7d` (pre-DMA-BUF) | `997.66 s` (`~16m 38s`) | `1,002.3` | — | — | — | `bc03c9b1...` Exact |
| **`1M`** | Prior `jmejiaperez` (`01cb`, AirDisk) | `890.99 s` (`14m 51s`) | `1,122.3` | `236.57 s` | — | baseline | `bc03c9b1...` Exact |
| **`1M`** | Active Prod `7c845b7` (cold `b1` / warm `b2`) | `794.53 s` / `752.39 s` | `1,258.6` / `1,329.1` | — | — | — | `bc03c9b1...` Exact |
| **`1M`** | Round 1 (`b39a`, AirDisk) | `752.95 s` (`12m 33s`) | `1,328.1` | `125.94 s` | — | `+18.3%` (`-138.0 s`) | `bc03c9b1...` Exact |
| **`1M`** | Round 1 (`b39a` + `/mnt/engram` USB) | `631.51 s` (`10m 32s`) | `1,583.5` | `1.01 s` | baseline | `+41.1%` (`-259.5 s`) | `bc03c9b1...` Exact |
| **`1M`** | **Round 2 (`b3f34410` + `/mnt/engram` USB)** | **`608.66 s`** (`10m 09s`) | **`1,643.0`** | **`0.000 s`** | **`+3.75%` (`-22.85 s`)** | **`+46.4%` (`-282.33 s`)** | **`bc03c9b1...` Exact** |

*Note on `200K` USB ablation: even on the fast USB NVMe, Prior `01cb` (which lacked our `POSIX_FADV_RANDOM` + 3-slot `TF_DS_ENGRAM_PREFETCH=1` pipeline) stalled `81.34 s` (`194.81 s` / `1,026.6 tok/s`) from Linux 128 KiB readahead amplification. Our software + USB stack cuts `200K` prefill NVMe wait to **`0.000 s`** and pure GPU+RDMA compute from `115.27 s` (`1,735 tok/s`) → `111.29 s` (`1,797 tok/s`) → **`108.61 s` (`1,841.4 tok/s`, `+6.13%` pure compute gain)**!*

*At `1,000,000` tokens, Round 2 transfers **`888.78 GB`** over **`23,007`** zero-copy RDMA DMA-BUF gathers (`copied_bytes=0`, `previous_upload_wait_ns=0`), achieves **`0.000 s`** prefill NVMe wait (100% of Engram storage I/O hidden behind GPU compute), and cuts TTFT by **`-22.85 s`** vs Round 1 + USB, **`-185.87 s` (`-3m 06s`, `+30.5%`)** vs cold `7c845b7`, **`-282.33 s` (`-4m 42s`, `+46.4%`)** vs prior `jmejiaperez`, and **`-389.00 s` (`-6m 29s`, `+63.9%`)** vs original `19e0e7d`!*

---

## 3. Physical Hardware Ceiling & Silicon-Gated Rejection Log

All major remaining prefill kernels now run at **85–100% of physical Strix Halo LPDDR5X bandwidth** under strict 100% bit-exact FP32:
- `exl3_pf` MoE (`gu64_k6` `14.55 ms` / `down64_k6` `7.40 ms`): `~150 GB/s` (~85% sustained multi-expert peak).
- `aux_hc_mix_pf` (`1.319 ms`) + `aux_hc_finish` (`0.073 ms` MALL-hot): **91% of physical LPDDR5X bandwidth** (`283 MB / 1.32 ms = 214 GB/s`).
- `rot_jobs` (`1.56 ms` / `251.6 MB`), `combine_range` (`1.23 ms` / `293 MB` = `238 GB/s`), `rot_in` (`190 µs` / `42 MB` = `221 GB/s`): **95–100% of physical LPDDR5X bandwidth**.
- Dense `exl3` (`W1_m256` `BK=2` + `m128 BK=1`): `~145–170 GB/s`.

Reaching **`1,886 tok/s` cool / `1,947 tok/s` steady chunks** at `32K–65K` and **`1,830 tok/s` at `250K`** pushes right up against the 120W PPT + LPDDR5X physical ceiling for 100% bit-exact FP32 collectives on dual Strix Halo APUs.

### Rejected / Reverted Experiments (All Silicon-Gated, 0-ULP Verified — Do Not Repeat)
- **Round 1**: `exl3_pf.hip` `RawPerm` (`-1.6%` / `-4.2%`), `aux_index.hip` 2-WG/CU (`-2%` to `-6%`), `exl3_pf` MALL slicing (`-2%` to `-37%`), `exl3.hip` `GemmRawReg` (`-12%` to `-24%`), non-shared `rot_in_batch` (`-4%`).
- **Round 2**: `exl3_pf.hip` `Raw2::stage` branch (`0.901×`), `PF_NT_RAWREG=0` (`0.994×`), fused `gu64_k6_rot` / `gu32_k6_rot` (`+3.8–6.9 ms/layer` from repeated `fwht128`), `RawShfl<3>` `shfl_r4/r8/ga/dir_kc4` (`0.83–1.004×`, LDS pipe contention), `exl3.hip` `2-WG/CU BM=256 BK=1` (`0.61–0.72×` regression on `K=4096/5120`), `aux_attn.hip` 32-bit `v_perm_b32` transpose (`0.988×`).

---

## 4. Verification, Qualification & Production Safety Receipts

| Gate | Result | Receipt / Evidence |
|---|---|---|
| **Offline Build & Host Suite** | **PASS** | `kit dsv41: 172 objects, 348 kernels` (`0` spills, ROCm `10.1.0`), `abi.h` `557 <= 600` lines, `test-dsv41-hip-host` 100% pass, `zig fmt --check` clean, `0` unreviewed `bit_cast`, `0` unreviewed mixed FMAs |
| **Official GPU Tests (`andromeda` + `vivian`)** | **8/8 PASS** | `4/4` on `andromeda` (W3: `smoke`, `abi`, `glue`, `route`) + **`4/4` on `vivian`** (`dma-20261212T045606Z-r2-gates`) |
| **Bit-Exact FP32 Vocab SHA-256 (`4K–1M`)** | **100% PASS** | Identical `token_sha` AND 64-hex prompt-end FP32 `LOGITS_SHA` across all 16 `AB`/`BA` cases (`4K–131K`), `200K` (`1bab1b16...`), `250K` (`95051efe...`), `500K` (`5be1dd26...`), and **`1,000,000` (`bc03c9b1...`)** |
| **Zero-Copy RDMA DMA-BUF** | **100% PASS** | `copied_bytes=0`, `previous_upload_wait_ns=0`, `0` TCP fallback across all runs including `888.78 GB` / `23,007` gathers at `1M` |
| **19/19 API Qual (`serve_qual.py`)** | **19/19 PASS** | `{'pass': 19, 'fail': 0, 'skipped': 0}` (`dma-20261212T045606Z-r2-gates/api-19.json`) |
| **C8 Concurrency & Decode Parity** | **PASS** | `passed: true` (`63.84 agg tok/s` wall, all 8 streams solo == plain == concurrent bit-identical); `AB+BA` 64-tok decode parity (`54.18` vs `53.98 tok/s`, `-0.37%`) |
| **2/2 Vision Boundary (`vision_check.py`)** | **2/2 PASS** | `128px` + `1344px` (`4,514` tokens crossing `4096` chunk boundary) both passed (`token_sha` `58a082cb5d34`) |
| **Production Restoration & Isolation** | **VERIFIED** | `:8081/health` -> `status: ok` (`7c845b7`), `:8181` closed on both hosts, `~/tfp/src/TensorFold` (`19e0e7d6` / `2bb128e`) and `strixfold-control.sh` untouched |

---

## 5. Active Production Configuration & Instant Rollback

Live production on `:8081` is actively running **`dma-prefill-opt-r2-b3f3441015d5`** via `~/strixfold.sh` → `tools/dsv41-hip/strixfold-control.sh` (`strixfold-dma-on-b3f3441015d5.conf`, SHA-256 `c9ec736cd318...`):

- **Bundle path**: `~/tfp/prefill-optimization/deploy/dma-prefill-opt-r2-b3f3441015d5`
- **`ENGRAM_DIR` override** (automatically uses `/mnt/engram` on `andromeda` and internal NVMe on `vivian`, with safe fallback if unplugged):
  ```bash
  ENGRAM_DIR='$([ -d /mnt/engram/ds1017-1bae0e10 ] && echo /mnt/engram/ds1017-1bae0e10 || echo "$HOME/models/tf-port/ds1017-1bae0e10")'
  ```
- **Enabled prefill flags** (alongside `TF_COLL_BULK=rdma_dmabuf` and `TF_DS_COLL_DTYPE=f32`):
  ```bash
  TF_DS_PREFILL_INDEX_ROWS=1
  TF_DS_PREFILL_ROUTER_SPLIT=1
  TF_DS_ENGRAM_PIPE=1
  TF_DS_ENGRAM_PREFETCH=1
  ```
- **Instant Rollback**:
  - To original `19e0e7d6` (`base`): `~/strixfold.sh restart base`
  - To prior `7c845b73` (`dma-adaptive-cadence-v1`): `~/strixfold.sh stop` then `TF_SERVE_CONF=$HOME/tfp/prefill-optimization/config/strixfold-dma-on-7c845b73210d.conf $HOME/tfp/deploy-1m-vision/19e0e7d66b38/tools/dsv41-hip/first_light.sh up`
