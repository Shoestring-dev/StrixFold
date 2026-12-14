# DMA-on index-row pilot results — 2026-12-11

The new index-row split showed **+1.375% uncached prefill throughput and −1.356% TTFT at 131,072 tokens**, saving **1.049 seconds** in the balanced pilot. Both orderings favored the split. This is a small observed gain from **two independent paired windows**, not strong production-promotion evidence: the existing stage-adjusted confidence interval includes zero. The experiment remains **off by default and not deployed**. The 2,000 tokens/s target is not met.

Both configurations below use **DMA-BUF**. Off/on means `TF_DS_PREFILL_INDEX_ROWS=0/1`, not switching the transport off. Both use the same native artifact `01cbd3e6a0bdd803c25a28f2f16b8497e9236ce9`. The active production artifact remains 7c; the fixed original-production reference remains 19e. No historical baseline was replaced.

## Balanced measured results

One measured request per size/mode/process, after one declared warmup per size/process, in AB and BA order. The table is the median of two measured requests per mode. All prompt tokens were uncached. Filesystem caches were not purged.

| Prompt tokens | Split off t/s | Split on t/s | Off TTFT s | On TTFT s | Paired throughput change |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 1,690.75 | 1,691.57 | 2.424 | 2.422 | +0.049% |
| 32,768 | 1,768.15 | 1,769.11 | 18.537 | 18.527 | +0.056% |
| 131,072 | 1,694.98 | 1,718.30 | 77.343 | 76.295 | +1.375% |

At 131K, off throughput ranged 1692.75–1697.21 t/s; on ranged 1714.28–1722.32 t/s. Off TTFT ranged 77.242–77.445s; on 76.116–76.473s. The paired throughput effect has pointwise 95% CI **[+0.063%,+2.705%]**, but the existing stage-adjusted interval is **[−2.519%,+5.425%]**. The stricter gate is inconclusive. The short-context effects are about +0.05% with intervals crossing zero; those sizes do not activate the optimization. Do not describe these as short-prompt speedups.

The measured on median 1718.30 t/s needs a further 16.39% throughput increase to reach 2000 t/s at 131K. Contexts 262K and above, including one million, were **not measured for this change**. No DGX Spark parity is established.

## What was actually verified

- Both GPUs passed nine small native score/key/tile-max correctness cases, including production FP4-quantize/dequantize BF16 query values, uneven half-row views, causal masks, allocation guards and CPU bounds where finite.
- Check mode at 131K completed 198 selected-index exchanges per rank across two requests, **830472192 bytes/rank**, and verified every selected int64 against replicated full-row scoring.
- Each normal on process also completed 198 index exchanges/rank, with **zero reference checks**. Both rank logs report only `bulk_dmabuf` for `prompt_index`; controls report zero index exchanges. There was no TCP/staging fallback for this payload.
- All 40 requests across the control/check/AB/BA windows, including declared warmups, have identical frozen input hashes, generated-token hashes and full prompt-end FP32 vocabulary hashes at each context. Normal split mode passes independently of check-mode synchronization.
- Post-timing functional checks passed: **19/19 API cases**, eight simultaneous deterministic replies matching isolated and non-speculative replies, and two synthetic vision cases including an image across a >4096-token boundary. These probes are excluded from timing. The C8 functional-probe tokens/wall-s is not a decode-only benchmark or a comparison with historical 137 t/s.
- Final host analysis/control tests: **77 passed**. The native build and earlier host-suite receipts are retained separately; no native source changed after 01cb.

The micro/normal numerical gates cover these shapes and inputs. Long concurrent prefills, odd eligible model tails, persistent cache restart compatibility, mixed long-prefill/decode and the full context range remain qualification work. Eight short requests and two synthetic images do not prove every long-context combination.

## Production versus merged-source control

The separate one-order control compared current 7c DMA-on against the new artifact with splitting off. It matched tokens/fullFP32 at 4K/32K/131K. Its observed 131K difference was 1607.67→1698.04 t/s and 81.543→77.204s TTFT. **Do not attribute that 5.62% to code:** production's earlier request read roughly 1.47 GiB on Andromeda and 0.51 GiB on Vivian, whereas the later candidate read only a few MiB; GPU activity/clocks also differed. It lacks a reverse control. This result is separate from the same-artifact 1.375% index-split effect, and neither percentage can be added to historical original-production gains.

## Resource and recovery record

Four approved bounded windows completed and restored the captured 7c service, with an independent watchdog, 15-minute work budget/five-minute recovery reserve and 8 GiB available-memory floor. The initial approved repair restart re-established missing GPU-lock helpers; they remain owned.

Across 40 measured request/host resource intervals: **zero RDMA error/retry/discard deltas**, minimum available memory 12.026 GiB. Timed AB/BA minima were 12.808/12.750 GiB. Small system swap-ins were retained: Andromeda 456 pages in AB and 59 in BA, no timed swap-outs; the earlier check window had 31 pages in/3841 out. No OOM or GPU/Mellanox fault was found in either kernel journal since approval.

At 131K, normal on GPU activity was about 95%; sampled clocks were 2467–2482 MHz versus 2503–2510 MHz off. NIC traffic averaged about 12.36–12.42 Gbps per direction on versus 12.14–12.20 off. AB off read 45.5 MB of process data on Andromeda versus 0 on; in BA both process-read counts were 0 and the smaller positive effect remained. Host-wide NVMe reads are not exclusively Engram. These counters overlap and are not additive critical-path timings; high GPU activity alone does not prove useful compute saturation.

The final read-only audit verifies 225 original 19e native files, 178 current 7c files, 177 candidate native files and 279 candidate launcher files on **each** host. Current configuration, binary/kernel identity, original source branches/patches, context 1046510 and eight-stream capacity match the captured service. Both production rank processes and GPU-lock owners are live; no private 8181 listener remains. No model/Engram/cache deletion or production promotion occurred. Current process PIDs changed through the approved restarts.

## Reproduction and evidence

- [Raw compressed logs, frozen input IDs, counters, commands and manifests](performance/snapshots/dma-index-rows-20261211/README.md).
- [Machine-readable experiment](performance/experiments/index-row-split.json).
- [Source implementation and mode settings](DMA-INDEX-ROWS.md).
- [Historical break-even model and further gates](INDEX-ROWS-PERFORMANCE-MODEL.md). Its larger-context forecasts are not new measurements.

Use `index_rows_results.py` to recompute from the workspace and `compare_window_logits.py` for bounded offline diagnostics if future outputs differ. Stop/deploy requires its appropriate production approval; the branch controller retains its 7c pin. Keep the artifact and experiment default off pending stronger performance confidence and context expansion.
