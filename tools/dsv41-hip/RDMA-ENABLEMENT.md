> Latest branch modes: `bash tools/dsv41-hip/strixfold-control.sh` selects original19e for `base` and validated7c for `dma-off`/`dma-on`. The external `~/tfp/prefill-optimization/strixfold.sh` remains the older6f recovery tool. See [fixed-original regression tracking](PERFORMANCE-REGRESSIONS.md) for exact builds, committed improvements and cumulative comparison. Older6f instructions below remain historical.

# Enable direct GPU-buffer RDMA on the Strix Halo pair

The `jmejiaperez` branch supports optional bulk GPU DMA-BUF RDMA. It remains
default-off. Small collectives already use RDMA; this option moves large prefill
collectives from TCP to registered GPU communication buffers, avoiding bulk host
staging. The tested configuration also overlaps two ZIP gathers through a worker.
API, bootstrap and health-control TCP still exist.

This guide describes the existing Andromeda/Vivian installation. Preparing the
configuration is safe while production runs. **The activation commands restart
both ranks** and typically interrupt service for about 2–3 minutes. Reading this
guide or checking out the branch does not enable the option.

## Bash controller

The executable [strixfold-control.sh](strixfold-control.sh) wraps these commands.
On Andromeda, the convenience path is `~/tfp/prefill-optimization/strixfold.sh`.
It uses the existing tested binaries; no rebuild is needed.

Choose one start command when the engine is stopped:

```bash
~/tfp/prefill-optimization/strixfold.sh start base
~/tfp/prefill-optimization/strixfold.sh start dma-off
~/tfp/prefill-optimization/strixfold.sh start dma-on
```

`base` selects the original production configuration. `dma-off` selects the newer
build with legacy TCP bulk collectives, and `dma-on` selects direct DMA-BUF bulk
RDMA with two inflight gathers. Both newer modes preserve production features and
cache budgets, and use separate disk-cache roots.

```bash
~/tfp/prefill-optimization/strixfold.sh status
~/tfp/prefill-optimization/strixfold.sh stop
~/tfp/prefill-optimization/strixfold.sh restart dma-on
~/tfp/prefill-optimization/strixfold.sh restart dma-off
~/tfp/prefill-optimization/strixfold.sh restart base
```

Use `restart MODE` to switch a running engine. Plain `start MODE` refuses an
already-running server. Restart validates/prepares the selected config before
stopping the old one. A startup failure does not automatically start another mode;
inspect the logs, then explicitly start `base` if rollback is needed.

`prepare` checks the tested build identities, creates/checks the two separate
configs and copies them to Vivian without starting a model:

```bash
~/tfp/prefill-optimization/strixfold.sh prepare
```

The generated configs are `config/strixfold-dma-off.conf` and
`config/strixfold-dma-on.conf` under the investigation workspace on both hosts.
The controller refuses to overwrite a different local generated config. It leaves
the original `production-vision.conf`, `tensorfold.sh`, deployment links, models
and original cache directory intact. Stop/status read the latest run's recorded
config so that shutdown uses the selected mode. Run commands in a persistent
terminal/tmux session; no arguments print help without changing the engine.

The manual commands below remain available without the controller.

## Tested settings

Set these on **both ranks**:

```bash
TF_COLL_BULK=rdma_dmabuf
TF_COLL_BULK_PROGRESS=worker
TF_COLL_BULK_INFLIGHT=2
TF_COLL_BULK_SCHED=oldest_first
TF_COLL_BULK_CHUNK_MIB=4
TF_COLL_BULK_WINDOW=4
TF_COLL_BULK_SIGNAL_EVERY=1
TF_COLL_BULK_CPU=7
TF_COLL_BULK_PRODUCER_POLL_US=0
```

`TRANSPORT=rdma`, `PREFILL_SPLIT_LARGE=1` and `PREFILL_SPLIT_ZIP=1` are already set
in the production configuration. The existing engine affinity excludes CPU 7 and
its SMT sibling; the small-message proxy remains on CPU 6. Preserve those settings.

`COLL_STAGING=dma` alone does **not** enable direct bulk RDMA. It is the existing
staging setting. `rdma_dma` is a separate bulk mode that uses pinned-host staging;
use `rdma_dmabuf` for the direct GPU-buffer path described here.

The launcher uses `env -i`, and SSH does not propagate arbitrary shell exports.
Therefore, exporting these variables in your terminal is insufficient. Use the
configuration's `WRAP0` and `WRAP1` as shown below. The current branch launcher
forwards `COLL_BULK`, chunk and window config keys, but does not forward all worker
options. The wrapper recipe works with the original launcher too.

## Existing tested build

The immutable deployment already exists at this path under **each host's own**
home directory:

```text
~/tfp/prefill-optimization/deploy/rdma-overlap-cadence
```

Its native source commit is `6f2c542741dcece533ce66b08d412b7ed240436d`. Subsequent
commits on `jmejiaperez` change tools/documentation, with no native-code changes.
Both hosts' artifacts and serving kernel files were checked for equality. This
guide uses that build directly; no rebuild or production `current` symlink change
is needed. Do not substitute mutable `worktree/zig-out` artifacts.

For a different installation, build and deploy matching branch binaries and tools
on both hosts using [BUILD_AND_RUN.md](BUILD_AND_RUN.md), with builds performed
offline under the agreed memory limits. The original `~/tfp/build-rocm101.sh`
hardcodes the original checkout; invoking it does not build this separate worktree.
Exporting flags into the old production binary does not add the new implementation.

## Prepare a separate config on Andromeda

The following creates a copy of your current production configuration with only
the deployment, disk-cache root, optional collective counters and rank wrappers
overridden. It preserves the existing dashboard wrapper, API port, model, original
Engram, vision, DSpark, context, eight streams and cache budgets.

Use a **new disk-cache directory**: deployment/block identities differ, and disk
cache budget enforcement can sweep stale namespaces within a shared root. Keeping
the original root separate preserves its contents for rollback. The new root
starts without the old deployment's disk-prefix hits.

Run on Andromeda; this step does not stop or start inference:

```bash
python3 - <<'PY'
from pathlib import Path
import hashlib

base = Path.home() / "tfp/run/conf/production-vision.conf"
target = Path.home() / "tfp/prefill-optimization/config/direct-rdma-6f2c542.conf"
overrides = r'''

# Direct bulk RDMA; keep the original production config and current links intact.
DEPLOY_DIR='$HOME/tfp/prefill-optimization/deploy/rdma-overlap-cadence'
PROMPT_DISK_DIR='$HOME/strixfold-cache/vision-rdma-dmabuf-6f2c542'
COLL_STATS=1
STRIXFOLD_BULK_ENV='TF_COLL_BULK=rdma_dmabuf TF_COLL_BULK_PROGRESS=worker TF_COLL_BULK_INFLIGHT=2 TF_COLL_BULK_SCHED=oldest_first TF_COLL_BULK_CHUNK_MIB=4 TF_COLL_BULK_WINDOW=4 TF_COLL_BULK_SIGNAL_EVERY=1 TF_COLL_BULK_CPU=7 TF_COLL_BULK_PRODUCER_POLL_US=0'
WRAP0="/usr/bin/env $STRIXFOLD_BULK_ENV ${WRAP0:-}"
WRAP1="/usr/bin/env $STRIXFOLD_BULK_ENV ${WRAP1:-}"
unset STRIXFOLD_BULK_ENV
'''
content = base.read_bytes() + overrides.encode()
target.parent.mkdir(parents=True, exist_ok=True)
if target.exists():
    if target.read_bytes() != content:
        raise SystemExit(f"Existing config differs; review it instead of overwriting: {target}")
else:
    with target.open("xb") as f:
        f.write(content)
    target.chmod(0o600)
print(target)
print("SHA256", hashlib.sha256(content).hexdigest())
PY

bash -n "$HOME/tfp/prefill-optimization/config/direct-rdma-6f2c542.conf"
scp -p "$HOME/tfp/prefill-optimization/config/direct-rdma-6f2c542.conf" \
  node0:tfp/prefill-optimization/config/direct-rdma-6f2c542.conf
```

The config must have identical bytes on both hosts, at the same relative path
under each home. Literal `$HOME` paths expand on the respective host. Confirm:

```bash
sha256sum "$HOME/tfp/prefill-optimization/config/direct-rdma-6f2c542.conf"
ssh node0 'sha256sum "$HOME/tfp/prefill-optimization/config/direct-rdma-6f2c542.conf"'
```

## Activate when ready to restart

Run from your persistent terminal/tmux session on Andromeda. These commands use
the existing lifecycle interface, original launcher and production API port 8081.
They select the new deployment through the separate config; the original config,
deployment symlinks, model files and cache directory remain intact.

```bash
source "$HOME/tfp/env.sh"
cd "$HOME/tfp/deploy-1m-vision/current/tools/dsv41-hip"
unset RUN_ID

TF_SERVE_CONF="$HOME/tfp/run/conf/production-vision.conf" ./first_light.sh down && \
TF_SERVE_CONF="$HOME/tfp/prefill-optimization/config/direct-rdma-6f2c542.conf" ./first_light.sh up

TF_SERVE_CONF="$HOME/tfp/prefill-optimization/config/direct-rdma-6f2c542.conf" ./first_light.sh status
```

`up` compares both deployment/config/kit identities, starts both ranks, waits for
health, and runs the configured Paris probe. If startup fails, inspect the latest
rank logs and use the rollback commands below; `up` does not automatically restart
the original production config.

Your `tensorfold.sh` explicitly selects `production-vision.conf`. To keep this
candidate selected, use the commands above for later starts. Running the unchanged
`tensorfold.sh` selects the original deployment again. This guide does not edit
that script or replace your production config.

## Verify what actually started

```bash
curl -fsS http://192.168.100.79:8081/health
rg 'bulk_rdma mode=|persistent progress worker' \
  "$HOME/tfp/run/serve/latest/rank1.log"
ssh node0 'rg "bulk_rdma mode=|persistent progress worker" "$HOME/tfp/run/serve/latest/rank0.log"'
```

Both rank logs must show `mode=rdma_dmabuf`, `progress=worker`, `inflight=2`,
`schedule=oldest_first`, `signal_every=1`, `producer_poll_us=0`, and a persistent
worker on CPU 7. Health should show eight streams and usable context 1,046,510,
with warming finished. `status` should show both real ranks and their GPU locks.

Wrapper-injected flags do not appear in the launcher JSON's `env` dictionary;
verify the actual rank startup logs rather than interpreting a missing JSON key
as a disabled option. With `COLL_STATS=1`, orderly shutdown also logs bulk totals
and submitted routes: direct bulk uses `path=bulk_dmabuf` and reports zero bulk
staging-copy bytes. These counters are not a claim that all engine copies or all
TCP control traffic have disappeared.

## Roll back to original production

Stop the candidate with its config before starting the original config:

```bash
source "$HOME/tfp/env.sh"
cd "$HOME/tfp/deploy-1m-vision/current/tools/dsv41-hip"
unset RUN_ID

TF_SERVE_CONF="$HOME/tfp/prefill-optimization/config/direct-rdma-6f2c542.conf" ./first_light.sh down && \
TF_SERVE_CONF="$HOME/tfp/run/conf/production-vision.conf" ./first_light.sh up

TF_SERVE_CONF="$HOME/tfp/run/conf/production-vision.conf" ./first_light.sh status
```

No cache deletion, model change or deployment-link change is required. Keep both
cache directories; the original configuration selects its original cache root.

For a direct-inline experiment within the new build, set `TF_COLL_BULK=rdma_dmabuf`,
progress `inline`, inflight `1`, scheduler `round_robin`, and producer polling `0`
in **both** wrappers, then restart. To select legacy within the new build, also
set bulk mode `legacy` and signaling `1`. Changing only the bulk mode while
leaving incompatible worker/two-ticket options enabled fails initialization.

## Expected performance

The balanced short-context comparison measured about **2%** faster prefill for
the combined direct-worker/two-ticket path versus the same build's legacy path.
The final-build fixed-order spotcheck measured **3.20% at 32K / 2.50% at 65K**.
The separate 7–8% estimate versus historical production also includes earlier
batching/Engram changes and is not a measured RDMA-only gain. The 5% selection
gate and 2,000 uncached t/s target remain unmet; this guide documents an opt-in,
not a new default or a guaranteed long-context speedup.

See [results and limitations](RDMA-OVERLAP-RESULTS.md) and
[settings and ownership contracts](RDMA-OVERLAP-IMPLEMENTATION.md).
