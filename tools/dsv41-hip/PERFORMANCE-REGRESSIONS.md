# Original production and branch regression tracking

> Source integration, 2026-12-10: [orenaksakal's changes](UPSTREAM-INTEGRATION.md)
> are being integrated on top of this branch. The published results below belong
> to native 7c845b7. Merged native source needs a new build and qualification;
> the controller's stale-binary check intentionally refuses selecting it as 7c.

The directly measured throughput and TTFT tables are in
[original production to current branch](ORIGINAL-TO-CURRENT.md).
The [exact long-context comparison](LONG-CONTEXT-COMPARISON.md) covers 120000,
250000, 500000 and 1000000 uncached tokens with a separate first-after-start
protocol. Snapshot comparison rejects mixing the two measurement protocols.

The fixed reference is original production **19e0e7d**, not an intermediate
DMA-on build. Its commit, original configuration SHA256 and 225 native file hashes
are committed in `performance/original-production.json`. The reference is never
replaced when a later optimization succeeds.

All retained improvements are on `jmejiaperez`. The versioned
`performance/improvements.json` ledger records the actual source commit,
qualification evidence and kind of benefit for each change. It separates GPU
throughput, CPU use, memory and latency guards. Evidence is committed with hashes;
experimental candidates with no demonstrated gain remain unselected. Historical
build/artifact commit labels are kept separate from the commits introducing the
implementation.

Verify source ancestry, evidence integrity and the compiled native source:

```bash
cd ~/tfp/prefill-optimization/worktree
python3 tools/dsv41-hip/performance_regression.py verify
```

The verifier checks that every retained change and supporting fix is in branch
history, linked evidence matches its recorded digest, and the `zig` subtree
matches the validated native artifact. A new native change requires a new build,
qualification and artifact pin before being advertised as the tested branch mode.
Tools/documentation commits alone require no native rebuild.

## Operator modes in this branch

On Andromeda, the home-directory launcher `~/strixfold.sh` forwards arguments to
this branch's controller. Its source is `tools/dsv41-hip/strixfold-home.sh`.
Run it from any directory; no arguments display help without starting a model:

```bash
~/strixfold.sh restart dma-on
~/strixfold.sh status
```

Changing modes restarts both ranks. No rebuild is needed while native source
matches the existing validated build. The repository commands are also available:

```bash
bash tools/dsv41-hip/strixfold-control.sh prepare
bash tools/dsv41-hip/strixfold-control.sh restart base
bash tools/dsv41-hip/strixfold-control.sh restart dma-off
bash tools/dsv41-hip/strixfold-control.sh restart dma-on
```

`prepare` only verifies/copies separate configuration files. Each explicit
`restart` stops both ranks and loads the chosen mode; do this in a persistent
terminal. It preserves model files, original tables, configuration and cache
roots. Expected restart interruption is approximately 2–3 minutes, depending on
model/page residency.

| Mode | Pinned native build | Behavior |
|---|---|---|
| `base` | Original 19e0e7d | Original production configuration and implementation |
| `dma-off` | Validated 7c845b7 | Retained batching/Engram/memory improvements; legacy bulk transport; one producer region |
| `dma-on` | Validated 7c845b7 | Same common improvements; direct DMA-BUF worker/two-ticket path; two producer regions |

The existing external `~/tfp/prefill-optimization/strixfold.sh` remains pinned to
older 6f DMA modes as a recovery/historical tool. The commands above invoke the
**repository script** containing the latest validated mode selection. Its new
configuration filenames include `7c845b73210d`; existing 6f configuration files
are not overwritten. Updating branch files or running `prepare` does not promote
a build into the running production service.

The optional lower-CPU profile remains separate, with one producer region and
an adaptive 25µs pause above the 2048-row threshold. Its CPU saving is not added
to the two-region throughput percentage.

## Direct cumulative measurements

`production_compare.py` runs the actual original binary and the two current
branch modes using the same frozen input arrays, output reservation, model,
features, capacity and stream count. Both prompt-cache tiers are disabled for
uncached timing; filesystem caches are unpurged. Every process has a retained
warmup per context. Raw generated IDs, prompt-end full FP32 vocabulary hashes,
metrics, input/config/build hashes and resource samples remain available.

The initial direct comparison uses ABC then CBA order, three measured repeats per
process and two input seeds. Groups 4K/8K/16K, 32K and 65K each fit the existing
15 minute work plus5 minute recovery watchdog. At least 62 seconds healthy production
separate windows. Both hosts must retain 8 GiB MemAvailable; no rebuild or system
configuration change is needed. Each window restores the actual captured active
service, which can differ from the fixed *measurement reference*19e.

`performance_regression.py report --runs ... --output new-file.json` reports:

- Original production→branch DMA-off: cumulative common-path difference.
- Original production→branch DMA-on: cumulative complete optimized difference.
- Branch DMA-off→DMA-on: communication/producer-mode difference in that build.

Intervals cluster independent restarted windows, not repeats in one process.
All samples, min/max, warmups and failures remain; small negative or positive
points whose intervals include zero are inconclusive. New measurements never
add historical percentages or silently rename an intermediate build as the base.
The directly measured result snapshots belong in `performance/snapshots/`, with
a new filename for each candidate/benchmark version. The original identity file
and older snapshots remain intact for later regression checks.

Freeze completed windows into a new directory, including retained warmups,
exact input arrays, vocabulary records, resource samples and an integrity manifest:

```bash
python3 tools/dsv41-hip/freeze_production_comparison.py \
  --runs RUN_A RUN_B \
  --output tools/dsv41-hip/performance/snapshots/NEW_VERSION
```

The exporter refuses an existing destination and verifies that the copied
evidence reproduces the result. Configuration contents and environment dumps
are excluded. To recompute without the machine's investigation directory:

```bash
python3 tools/dsv41-hip/performance_regression.py report \
  --evidence-root tools/dsv41-hip/performance/snapshots/NEW_VERSION \
  --runs RUN_A RUN_B --output /tmp/new-comparison.json
```

Compare a subsequent snapshot with the previous branch result:

```bash
python3 tools/dsv41-hip/performance_regression.py compare \
  --previous tools/dsv41-hip/performance/snapshots/OLD_VERSION/comparison.json \
  --current tools/dsv41-hip/performance/snapshots/NEW_VERSION/comparison.json
```

This refuses a changed original reference, context grid or frozen input set.
It flags lower throughput, higher TTFT and loss of the original-normalized gain
for each branch mode. A flag is a potential regression: separate sessions can
have different filesystem and system state. Confirm it with paired previous
and new artifacts using the same inputs and settings before attributing it to
the source change. Keep both snapshots and the confirmation result in Git.

`production_suite.py` prints the bounded measurement plan by default. Explicit
`--run --benchmark-source CLEAN_CHECKOUT` uses the already approved windows.
Each context group has predeclared 2/4/8 independent-window checkpoints,
three repeats per process, and stage-adjusted intervals controlling those
three checks per comparison. Stop on a confirmed regression; otherwise retain
uncertainty if the 24-pair limit does not establish a positive interval.

The branch selector also refuses a stale binary when `zig` differs from the
validated native commit or has uncommitted native changes. It reports this before
any stop/restart, preserving the source changes. This prevents a later source
improvement from appearing enabled while an older binary is still selected.
