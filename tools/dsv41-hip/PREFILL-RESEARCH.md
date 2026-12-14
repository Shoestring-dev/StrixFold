# Dual Strix Halo prefill diagnostics

These tools implement the bounded research plan for Andromeda and Vivian. They add read-only Engram replay and optional collective observations; they do not change model precision, kernels, ZIP scheduling, Engram tables, network settings, production configuration, or cache formats.

`research_window.py` controls production lifecycle operations. Use it only within an approved maintenance window. The current local agreement allows at most 20 minutes per interruption: 15 minutes for work, five reserved for recovery. The controller requires tmux, checks the original production state, takes a cross-controller lock, and runs an independent recovery watchdog. Compilation runs with the existing eight-CPU/16-GiB scope after unloading both models. Available memory below 8 GiB or a stale resource sampler aborts private work. Recovery starts the original deployment and verifies both ranks, GPU locks, original configuration, eight streams, full context, and preservation of the original checkout's local files.

The scripts intentionally depend on the existing `~/tfp/prefill-optimization` workspace, its deterministic inputs, configs, lifecycle helpers, and `node0` SSH alias. They are an investigation harness for these hosts, rather than a generic deployment command. Raw results and receipts stay outside model and production directories.

## Storage replay

`engram_io_microbench.cpp` preserves its legacy positional interface and default buffered reads. Add `--io-mode direct` for aligned O_DIRECT reads, `--latency` for bounded per-thread histograms, and `--verify-buffered` for independent full-byte verification **after timing**. `--dump-output NEW_FILE` refuses to overwrite an existing file. No input/model file is writable through this tool.

Worker count is the number of worker threads **plus a participating caller**. Direct mode reads whole aligned pages separately for weight/scale rows; its runtime is not predicted engine throughput. Buffered runs can be warm even when prompt-cache hits are zero. Do not describe those samples as filesystem-cold.

From an approved tmux window:

```bash
python3 tools/dsv41-hip/storage_research.py --help
python3 tools/dsv41-hip/analyze_storage_research.py
python3 tools/dsv41-hip/test_engram_io_microbench.py /path/to/engram_io_microbench
```

The completed matrix has 288 trials in 144 matched host pairs, covering resident/unloaded models, buffered/direct I/O, 2/17/65 total threads, four actual lookup traces, and three repetitions. All returned-row hashes match. At 65 threads, median paired Andromeda/Vivian direct-read time ratios were 2.67 resident and 2.42 unloaded. Different kernels, filesystems, firmware/controllers, thermal state, and scheduling remain confounders. SMART access was denied; these results do not diagnose faulty hardware.

After exact-row deduplication, only 1.27–1.56% of aligned page bytes repeat. There is no demonstrated ≥5% end-to-end opportunity, so the gated page-reader prototype was not implemented. Byte redundancy is not a strict latency bound.

## GPU and collective observations

`TF_DS_PREFILL_TRACE=1` enables a bounded multiwriter host-event ring and requires a new `TF_DS_PREFILL_TRACE_FILE`. Default/unset/zero allocates no trace buffer and opens no trace file. File creation is exclusive, mode 0600. The scheduler drains ready prefixes at collective watermarks; proxy threads publish records only in memory. Overflow, failed writes, unknown records, and incomplete cross-rank identities invalidate analysis. The separate RDMA-to-global sequence map also has a fixed limit and reports overflow rather than silently losing attribution.

Each binary file begins with `TFPT0001`, followed by little-endian 48-byte records: `ns, seq, bytes, value` as u64; `site, part, rank, kind` as u32. Times are host CLOCK_MONOTONIC observations. They are not GPU completion timestamps. Event names and layout are defined in `prefill_trace.zig` and `analyze_pipeline.py`.

These traces require the existing eager configuration (`graphs=0`). They observe host collective calls, so they cannot describe HIP graph replays without additional replay-aware instrumentation.

```bash
# Each command owns a separate approved window and restores original production.
python3 tools/dsv41-hip/pipeline_research.py build --label NEW_IMMUTABLE_LABEL
python3 tools/dsv41-hip/pipeline_research.py timeline --label NEW_IMMUTABLE_LABEL
python3 tools/dsv41-hip/analyze_pipeline.py RESEARCH_RUN_ID
python3 tools/dsv41-hip/pipeline_research.py control --label NEW_IMMUTABLE_LABEL
python3 tools/dsv41-hip/pipeline_research.py reference --label prefill-final
python3 tools/dsv41-hip/pipeline_research.py counters --label NEW_IMMUTABLE_LABEL --kernel tf_ds_exl3_pf_experts_gu64_k6
python3 tools/dsv41-hip/analyze_counters.py RESEARCH_RUN_ID --kernel tf_ds_exl3_pf_experts_gu64_k6
```

The timeline phase captures both GPUs, both CPU traces, Engram joins/read intervals, resource counters, and start/end clock calibration. A short final request flushes records from the completed measured requests. A saved cutoff excludes that flush request from matching. `profile_stop.py` verifies the recorded private PIDs and executable paths, then signals both idle profiled ranks at aligned deadlines and waits for their profilers to finish. This preserves rank1's existing `_exit` hardware workaround; normal follower exit bypasses profiler finalization.

Analysis maps rank1 onto rank0 with interpolated clock offsets. Cross-rank attribution excludes the measured midpoint-uncertainty band. Kernel/copy intervals are unions; Engram, GPU-event waits, collective consume kernels, peer submission, and transport intervals can overlap. Never add those intersections as exclusive phases. A consume kernel can wait while occupying the GPU; kernel activity is not synonymous with useful computation. Both-submitted transport intervals include CPU polling, protocol and PCIe service, rather than pure network wire time.

Counter runs use one compatible group (`OccupancyPercent`, `L2CacheHit`, `MemUnitBusy`) and an exact kernel filter. Only fully contained prefill dispatches enter summaries. Initialization/decode samples, incomplete groups and duplicate metrics are rejected. Any group with a non-finite percentage or a percentage outside [0,100] is listed and excluded in full; this can bias the surviving shape mix, and range checks do not independently validate counter accuracy. Counter profiling and timestamp tracing perturb execution and are not acceptance throughput measurements. The untraced control runs three repetitions and functional, mixed-load, eight-stream, vision, and ZIP-boundary checks.

## Validation

The native v2 gate passed all 142 build steps and 524 tests with the real HCA enabled. Its GPU manifest is byte-identical to the retained inference build. Complete 32K final-vocabulary logits match the original reference. Standalone regression suites cover replay correctness and overwrite protection; recovery/deadline/PID guards; corrupt traces and interval unions; counter selection; and ring publication, overflow and wraparound. Detailed experimental receipts, limitations, and current conclusions live in the workspace reports.

## Completed evidence

`research-results-20261204.json` records the compact measurement evidence, quality exclusions, control/reference variability, numerical checks and recovery audit. Full raw inputs, CSV/JSONL profiles and 13 maintained investigation reports remain in the dedicated workspace. All 12 windows restored original production; the longest took 430.695 seconds. The untraced control/reference establishes no new throughput or TTFT gain. The 2000 uncached-token/s target remains unmet.
