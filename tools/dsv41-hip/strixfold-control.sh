#!/usr/bin/env bash
# Control the existing Andromeda/Vivian deployment without replacing its production config.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: strixfold-control.sh prepare
       strixfold-control.sh start   base|dma-off|dma-on
       strixfold-control.sh restart base|dma-off|dma-on
       strixfold-control.sh stop
       strixfold-control.sh status

prepare  Create/check separate configs and copy them to node0; no model starts.
start    Start the chosen mode; an already-running server is not stopped.
restart  Validate/copy the chosen config, then stop the current mode and start it.
stop     Stop both ranks using the latest run's recorded configuration.
status   Show both ranks and their GPU locks.

base     Original production configuration and deployment.
dma-off  Latest tested branch build, legacy TCP bulk path, inline progress.
dma-on   Latest tested branch build, direct GPU DMA-BUF RDMA, two producer regions.

Run on Andromeda in a persistent terminal/tmux session. No arguments print help.
Changing modes restarts both ranks. Model files and original caches stay intact.
EOF
}

mode_config() {
  case "$1" in
    base) printf '%s\n' "$PRODUCTION_CONF" ;;
    dma-off) printf '%s\n' "$WORKSPACE/config/strixfold-dma-off-0a80194b3a5a.conf" ;;
    dma-on) printf '%s\n' "$WORKSPACE/config/strixfold-dma-on-0a80194b3a5a.conf" ;;
    *) printf 'Unknown mode: %s (use base, dma-off or dma-on)\n' "$1" >&2; return 2 ;;
  esac
}

active_config() {
  python3 - "$HOME/tfp/run/serve/latest/resolved-rank1.json" "$PRODUCTION_CONF" <<'PY'
import json, sys
from pathlib import Path
record, fallback = map(Path, sys.argv[1:])
if not record.exists():
    print(fallback)
else:
    candidate = Path(json.loads(record.read_text())["config"])
    if not candidate.is_file() or not candidate.is_relative_to(Path.home()):
        raise SystemExit("Latest run's config is missing/outside this home; inspect before stopping.")
    print(candidate)
PY
}

lifecycle() {
  local config=$1 action=$2
  (
    cd "$LAUNCHER" || return
    unset RUN_ID
    TF_SERVE_CONF="$config" ./first_light.sh "$action" 9>&-
  )
}

check_builds() {
  python3 - "$WORKSPACE" "${BASH_SOURCE[0]}" <<'CHECKPY'
import hashlib,json,subprocess,sys
from pathlib import Path
expected='0a80194b3a5ad3bb695b803b90df26c6c385c778'
repo=Path(sys.argv[2]).resolve().parents[2]
if subprocess.run(['git','-C',str(repo),'diff','--quiet',expected,'HEAD','--','zig']).returncode:
    raise SystemExit('Branch native source differs from its validated binary; build/qualify the change and update the profile pin before starting this branch mode.')
if subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--','zig'],text=True).strip():
    raise SystemExit('Uncommitted native changes are not in the selected binary; preserve them and qualify a new artifact before advertising this mode.')
p=Path(sys.argv[1])/'deploy/dma-prefill-opt-r2-dash-0a80194b3a5a'
def inspect(p):
    r=json.loads((p/'DEPLOY.json').read_text())
    if r['commit']!=expected:raise RuntimeError('Tested native identity differs')
    files=json.loads((p/'NATIVE-SHA256.json').read_text())
    for name,digest in files.items():
        if hashlib.sha256((p/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Tested native file changed: '+name)
    return dict(commit=r['commit'],files=len(files),manifest_sha256=hashlib.sha256((p/'NATIVE-SHA256.json').read_bytes()).hexdigest())
local=inspect(p)
# Send the same verifier over stdin; config contents and credentials never enter argv/output.
program="import hashlib,json\nfrom pathlib import Path\nexpected="+repr(expected)+"\n"+"""def inspect(p):
    r=json.loads((p/'DEPLOY.json').read_text())
    assert r['commit']==expected,'Remote tested native identity differs'
    files=json.loads((p/'NATIVE-SHA256.json').read_text())
    assert all(hashlib.sha256((p/n).read_bytes()).hexdigest()==h for n,h in files.items()),'Remote native integrity failed'
    return dict(commit=r['commit'],files=len(files),manifest_sha256=hashlib.sha256((p/'NATIVE-SHA256.json').read_bytes()).hexdigest())
print(json.dumps(inspect(Path.home()/'tfp/prefill-optimization/deploy/dma-prefill-opt-r2-dash-0a80194b3a5a')))
"""
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','node0','python3','-'],input=program,text=True,capture_output=True,check=True,timeout=30)
assert json.loads(r.stdout)==local,'Native identities differ across hosts'
print('Verified latest tested branch native files on both hosts')
CHECKPY
}


copy_config() {
  python3 - "$1" <<'COPYPY'
import hashlib,os,shlex,subprocess,sys
from pathlib import Path
p=Path(sys.argv[1]);data=p.read_bytes();relative=str(p.relative_to(Path.home()));digest=hashlib.sha256(data).hexdigest()
program="import hashlib,os,sys\nfrom pathlib import Path\np=Path.home()/"+repr(relative)+"\ndata=sys.stdin.buffer.read()\nassert hashlib.sha256(data).hexdigest()=="+repr(digest)+"\n"+"""assert not p.is_symlink(),'Refuse remote symlink destination'
p.parent.mkdir(parents=True,exist_ok=True)
if p.exists():
    assert p.read_bytes()==data,'Remote mode configuration differs; preserve it'
else:
    fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'wb')as f:f.write(data)
print('Matching separate mode configuration verified')
"""
subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','node0','python3 -c '+shlex.quote(program)],input=data,check=True,timeout=30)
COPYPY
}

prepare_configs() {
  check_builds || return
  python3 - "$PRODUCTION_CONF" "$WORKSPACE/config" <<'PY' || return
from pathlib import Path
import hashlib, os, sys
base, directory = map(Path, sys.argv[1:])
source = base.read_bytes()
directory.mkdir(parents=True, exist_ok=True)
for mode in ("off", "on"):
    enabled = mode == "on"
    values = {
        "TF_COLL_BULK": "rdma_dmabuf" if enabled else "legacy",
        "TF_COLL_BULK_PROGRESS": "worker" if enabled else "inline",
        "TF_COLL_BULK_INFLIGHT": "2" if enabled else "1",
        "TF_COLL_BULK_SCHED": "oldest_first" if enabled else "round_robin",
        "TF_COLL_BULK_CHUNK_MIB": "4", "TF_COLL_BULK_WINDOW": "4",
        "TF_COLL_BULK_SIGNAL_EVERY": "1", "TF_COLL_BULK_CPU": "7",
        "TF_COLL_BULK_PRODUCER_POLL_US": "0",
        "TF_COLL_BULK_PRODUCER_POLL_MIN_ROWS": "0",
        "TF_COLL_BULK_PRODUCER_FENCE": "event",
        "TF_COLL_BULK_PRODUCER_TILES": "2" if enabled else "1",
    }
    if enabled:
        values.update({
            "TF_DS_PREFILL_INDEX_ROWS": "1",
            "TF_DS_PREFILL_ROUTER_SPLIT": "1",
            "TF_DS_ENGRAM_PIPE": "1",
            "TF_DS_ENGRAM_PREFETCH": "1",
        })
    flags = " ".join(k + "=" + v for k, v in values.items())
    cache = "vision-rdma-dmabuf-0a80194b3a5a" if enabled else "vision-rdma-legacy-0a80194b3a5a"
    suffix = (
        "\n\n# strixfold-control.sh: separate config, original model/cache paths preserved.\n"
        "DEPLOY_DIR='$HOME/tfp/prefill-optimization/deploy/dma-prefill-opt-r2-dash-0a80194b3a5a'\n"
        "ENGRAM_DIR='$([ -d /mnt/engram/ds1017-1bae0e10 ] && echo /mnt/engram/ds1017-1bae0e10 || echo \"$HOME/models/tf-port/ds1017-1bae0e10\")'\n"
        f"PROMPT_DISK_DIR='$HOME/strixfold-cache/{cache}'\n"
        "COLL_STATS=1\n"
        f"STRIXFOLD_BULK_ENV='{flags}'\n"
        'WRAP0="${WRAP0:-} /usr/bin/env -u TF_COLL_BULK_PRODUCER_POLL_FILE -u TF_DS_PREFILL_PRODUCER_TILES_FILE $STRIXFOLD_BULK_ENV"\n'
        'WRAP1="${WRAP1:-} /usr/bin/env -u TF_COLL_BULK_PRODUCER_POLL_FILE -u TF_DS_PREFILL_PRODUCER_TILES_FILE $STRIXFOLD_BULK_ENV"\n'
        "unset STRIXFOLD_BULK_ENV\n"
    )
    target = directory / f"strixfold-dma-{mode}-0a80194b3a5a.conf"
    content = source + suffix.encode()
    if target.is_symlink():
        raise SystemExit("Refuse local symlink configuration destination")
    if target.exists():
        if target.read_bytes() != content:
            raise SystemExit(f"Config differs; review rather than overwrite: {target}")
    else:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(content)
    print(f"Prepared {target} SHA256={hashlib.sha256(content).hexdigest()}")
PY
  bash -n "$WORKSPACE/config/strixfold-dma-off-0a80194b3a5a.conf" || return
  bash -n "$WORKSPACE/config/strixfold-dma-on-0a80194b3a5a.conf" || return
  copy_config "$WORKSPACE/config/strixfold-dma-off-0a80194b3a5a.conf" || return
  copy_config "$WORKSPACE/config/strixfold-dma-on-0a80194b3a5a.conf" || return
}

prepare_mode() {
  local mode=$1
  mode_config "$mode" >/dev/null || return
  if [[ $mode != base ]]; then prepare_configs; fi
}

dispatch() {
  local action=$1 mode=${2:-} config
  case "$action" in
    prepare) prepare_configs ;;
    start|restart)
      prepare_mode "$mode" || return
      config=$(mode_config "$mode") || return
      if [[ $action == restart ]]; then
        local previous
        previous=$(active_config) || return
        lifecycle "$previous" down || return
      fi
      lifecycle "$config" up || return
      lifecycle "$config" status
      ;;
    stop)
      config=$(active_config) || return
      lifecycle "$config" down || return
      lifecycle "$config" status
      ;;
    status) config=$(active_config) || return; lifecycle "$config" status ;;
  esac
}

main() {
  local action=${1:-help}
  case "$action" in
    help|-h|--help) usage; return 0 ;;
    start|restart)
      [[ $# == 2 ]] || { usage >&2; return 2; }
      case "$2" in base|dma-off|dma-on) ;; *) usage >&2; return 2 ;; esac
      ;;
    prepare|stop|status) [[ $# == 1 ]] || { usage >&2; return 2; } ;;
    *) usage >&2; return 2 ;;
  esac
  WORKSPACE="$HOME/tfp/prefill-optimization"
  PRODUCTION_CONF="$HOME/tfp/run/conf/production-vision.conf"
  LAUNCHER="$HOME/tfp/deploy-1m-vision/19e0e7d66b38/tools/dsv41-hip"
  [[ -x $LAUNCHER/first_light.sh && -f $PRODUCTION_CONF ]] || {
    printf 'Expected Andromeda installation is missing.\n' >&2; return 1;
  }
  source "$HOME/tfp/env.sh"
  mkdir -p "$WORKSPACE"
  exec 9>"$WORKSPACE/strixfold-control.lock"
  flock -n 9 || { printf 'Another strixfold-control command is running.\n' >&2; return 1; }
  dispatch "$@"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then main "$@"; fi
