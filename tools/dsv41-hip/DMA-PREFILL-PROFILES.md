# Optional DMA-BUF prefill profiles

Status: CPU qualification is complete. Fixed-startup speed confirmation is complete; both 32K/65K pass the predeclared stage-adjusted confidence requirement. Production remains on captured 6f DMA-on. Preparing files does not activate a profile. See [final measured results](DMA-GAIN-RESULTS.md).

The tested native build and GPU objects already exist identically on both hosts:
`~/tfp/prefill-optimization/deploy/dma-adaptive-cadence-v1`, compiled from
`7c845b73210d63aa71094fb6385dc3afce703ac8`. No rebuild is needed to use that
immutable build. Updating a source checkout alone does not enable these options;
old 6f binaries do not implement producer regions or the adaptive threshold.

`prepare-dma-prefill.sh speed|cpu` verifies the tested native artifact on both
hosts and writes matching separate configurations with mode 0600 permissions. It preserves the operator
configuration's 1 GiB memory prompt cache, 256 GiB disk quota, model/Engram paths,
1,046,510 API context limit, 8 streams, DSpark, vision and API settings. Research
zero-cache or private port 8181 settings are not copied into this profile. It selects a new
persistent-cache root because cross-build cache reuse is not established;
original cache roots are retained for rollback. It refuses differing existing
output files and does not start/stop either rank.

Run from Andromeda after the released qualification record is complete:

```bash
cd ~/tfp/prefill-optimization/worktree
bash tools/dsv41-hip/prepare-dma-prefill.sh speed
# Or choose the separate lower-CPU profile:
bash tools/dsv41-hip/prepare-dma-prefill.sh cpu
```

For a later operator-authorized activation, both ranks restart together using
the prepared configuration. The expected interruption is about 2–3 minutes based
on observed load times; actual model/page residency varies. Current configuration
and original cache roots provide rollback. Example operator commands for speed:

```bash
~/tfp/prefill-optimization/strixfold.sh stop
source ~/tfp/env.sh
cd ~/tfp/deploy-1m-vision/19e0e7d66b38/tools/dsv41-hip
TF_SERVE_CONF="$HOME/tfp/prefill-optimization/config/strixfold-prefill-speed-7c845b73210d.conf" ./first_light.sh up
TF_SERVE_CONF="$HOME/tfp/prefill-optimization/config/strixfold-prefill-speed-7c845b73210d.conf" ./first_light.sh status
```

For CPU, replace `speed` with `cpu` in the configuration path. These are explicit
operator actions, not actions performed by the preparation script. Verify health,
resolved native commit 7c845b7 and both ranks' effective environment before relying
on the chosen profile. The external `~/tfp/prefill-optimization/strixfold.sh` remains pinned to6f.
The repository `tools/dsv41-hip/strixfold-control.sh` now selects the validated7c
build for `dma-on` and `dma-off`, with original19e still selected by `base`.
See [regression tracking and branch mode commands](PERFORMANCE-REGRESSIONS.md).

Rollback after stopping the selected profile:

```bash
~/tfp/prefill-optimization/strixfold.sh restart dma-on
```

This uses the existing 6f DMA-on configuration. Do not substitute the historical
19e deployment link for the captured active baseline. No original cache deletion
or model/Engram rewrite is necessary.

The environment overrides must be appended **after** existing per-rank `WRAP`
contents: the operator wrapper already includes an inner `env` with baseline
bulk options. Prepending a new value can be silently overridden by that inner
value. Preparation appends the selected flags on both ranks and removes private
benchmark control-file variables.

See [implementation, validation and limits](DMA-GAIN-IMPLEMENTATION.md). Neither
profile reaches 2000 uncached t/s in the completed measurements.

For the CPU profile, a short request can leave the shutdown statistic
`pause_us=0`: it reports the current adaptive pause after the last chunk. The
configured policy is still `TF_COLL_BULK_PRODUCER_POLL_US=25` with
`TF_COLL_BULK_PRODUCER_POLL_MIN_ROWS=2048`. Verify the effective environment on
both ranks and the accumulated pause count. For the speed profile, a sufficiently
large supported prompt should report nonzero `bulk_rdma_tiles prepared_gathers`
and two published regions per prepared gather.
