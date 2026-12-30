#!/bin/bash
# run.sh TEXTS.json RUN_ID CONF [--build DEPLOY_DIR] [KEY=VALUE...]: the KL check (docs/KL-CHECK.md), on node1.
#   TEXTS.json   quick.json or normal.json of texts.py, or prompt-quick.json or prompt-normal.json of prompt_texts.py
#   RUN_ID       names the results, ~/tfp/qual/out/kl-RUN_ID: never used before, it starts with a letter or a digit
#   CONF         the serve.conf of your pair, on this box; it is only read
#   --build      the deployment under test, with this tool in it, in the same place on both boxes ('$HOME/...').
#                Without it CONF's own deployment is tested, with the settings that follow
#   KEY=VALUE    serve.conf settings of the run under test
# Four servers start one after another on 127.0.0.1:KL_PORT of node0: a, CONF as it is; b, the one under test; c1 and c2, a
# nudged by a rounding error. Then kl.py compares them. With prompt_texts.py's texts two servers are enough: the first
# reads them for a, c1 and c2, the second for b, and prompt_kl.py compares.
# Stop your own server first, and start it again afterwards: run.sh does neither. Each run takes both boxes' GPU locks and RUN_S seconds at most (default 1800). On every way out, TERM, INT
# and HUP too, both servers are stopped and the locks given back; if that cannot be confirmed, the last lines say on which
# box and what to look at. Nothing on the boxes watches over run.sh: if it is killed with SIGKILL, or node0 can no longer be
# reached, a server can keep running, and a lock holder for RUN_S + 1800 seconds. To look, on each box (R: node0 0, node1 1):
#   cat ~/tfp/qual/kl/RUN_ID/runs/*/rankR.pid ~/tfp/qual/locks/kl-RUN_ID-*.pid | xargs -r ps -o pid,stat,args -p
#   systemctl --user list-units 'tfp-rank*'                   (only with SPAWN_UNIT=1)
# and to end what is still there: kill PID, the server's first, then the lock's (sleep). Paths have no spaces.
# Exit 0: SAME. 1: DIFFERENT or LOOK, or a run failed. 2: BROKEN, or wrong use. 3: NOT ENOUGH.
set -uo pipefail
usage() { sed -n '2,/^set /{/^#/s/^# \{0,1\}//p}' "$0" >&2; exit 2; }
wrong() { echo "run.sh: $*" >&2; exit 2; }
[ $# -ge 4 ] || usage
TEXTS=$1 RID=$2 CONF=$3; shift 3
BUILD=
if [ "$1" = --build ]; then BUILD=${2:?DEPLOY_DIR}; shift 2; fi
KL_PORT=${KL_PORT:-18097}
KDIR=$(cd "$(dirname "$0")" && pwd)
unset QCONF_RANK0 QCONF_RANK1  # (qual_lib.sh would start a rank from another configuration)
RUN_S=${RUN_S:-1800}
[[ $RUN_S =~ ^[1-9][0-9]{0,4}$ ]] || wrong "RUN_S is seconds, not $RUN_S"
for v in "$HOME" "$KDIR" "$TEXTS" "$CONF" "$BUILD"; do [[ $v != *[[:space:]]* ]] || wrong "a space in the path $v: use one without"; done
[ -f "$TEXTS" ] && [ -f "$CONF" ] || wrong "no $TEXTS or no $CONF"
[[ $RID =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]] || wrong "RUN_ID is letters, digits, dots and dashes, a letter or digit first, not $RID"
[[ $KL_PORT =~ ^[1-9][0-9]{3,4}$ ]] && [ "$KL_PORT" -ge 1024 ] && [ "$KL_PORT" -le 65535 ] || wrong "KL_PORT is a port from 1024 to 65535, not $KL_PORT"
[[ $BUILD != *[\'$'\n']* ]] || wrong "--build takes a path without quotes"
for kv in "$@"; do [[ $kv =~ ^[A-Z][A-Z0-9_]*=[^\']*$ && $kv != *$'\n'* ]] || wrong "not KEY=VALUE, or a quote in it: $kv"; done
for kv in "$@"; do case $kv in SERVE_HOST=*|SERVE_PORT=*|RUN_ROOT=*|FORCE*=*) wrong "${kv%%=*} is the check's own";; esac; done
python3 -c 'import numpy' || wrong "kl.py needs numpy on this box"
PROMPTS=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("window", 0))' "$TEXTS") || exit 2
OUT=$HOME/tfp/qual/out/kl-$RID D=tfp/qual/kl/$RID   # D: under $HOME, on both boxes
P="\$HOME/$D"

# every way to node0 ends: no answer to the connection, a peer that is gone, or SSH_S seconds (a run's texts take longer)
SSH_O=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
ssh() { command timeout --foreground -k 5 "${SSH_S:-150}" ssh "${SSH_O[@]}" "$@"; }
scp() { command timeout --foreground -k 5 "${SCP_S:-900}" scp "${SSH_O[@]}" "$@"; }

# conf_of NAME LINE...: CONF, then what every run of the check needs, then the run's own lines (the last value of a key counts)
conf_of() {
  local name=$1; shift
  # shellcheck disable=SC1090
  (source "$CONF" >/dev/null
    need=$(python3 -c 'import json, sys; print(max(len(t["prompt"]) + len(t["tokens"]) for t in json.load(open(sys.argv[1]))["texts"]) + 64)' "$TEXTS")
    cat "$CONF"; echo
    echo "# ---- the KL check's run $name (kl/run.sh)"
    echo "SERVE_HOST=127.0.0.1"; echo "SERVE_PORT=$KL_PORT"; echo "API_KEY_FILE="; echo "RUN_ROOT='$P/runs'"
    if [ "$PROMPTS" = 0 ]; then echo "PROMPT_CACHE_GIB=0"; else echo "PROMPT_CACHE_GIB=2"; fi  # (some prompts go on from others)
    echo "PROMPT_DISK_GIB=0"; echo "REPLY_STATES=0"
    if [ "$STREAMS" -lt 2 ]; then echo "STREAMS=2"; fi
    if [ "$PARALLEL" -lt 2 ]; then echo "PARALLEL=2"; fi
    if [ "$ROUND_ROWS" -lt 16 ]; then echo "ROUND_ROWS=16"; fi
    if [ "$CONTEXT" -lt "$need" ]; then echo "CONTEXT=$(((need + 2047) / 2048 * 2048))"; echo "POOL="; fi
    for v in "$@"; do printf "%s='%s'\n" "${v%%=*}" "${v#*=}"; done) >"$OUT/$name.conf"
}

# the directories are new on both boxes: nothing of an earlier run, or of anything else, is written over
mkdir -p "$HOME/tfp/qual/out" "$HOME/tfp/qual/kl"
mkdir "$OUT" 2>/dev/null || wrong "$OUT exists: take another RUN_ID"
mkdir "$HOME/$D" 2>/dev/null || wrong "$HOME/$D exists: take another RUN_ID"
under=("$@"); [ -z "$BUILD" ] || under+=("DEPLOY_DIR=$BUILD")
runs=(a b c1 c2) first=$P/a.out compare=kl.py
if [ "$PROMPTS" != 0 ]; then
  runs=(a b) first=$P/a.out,$P/c1.out,$P/c2.out compare=prompt_kl.py
  under=(PREFILL_KL=- ${under[@]+"${under[@]}"})  # (another PREFILL_KL among the settings plants an error in b)
fi
conf_of a "FORCE=$P/texts.json" "FORCE_OUT=$first" $([ "$PROMPTS" = 0 ] || echo PREFILL_KL=-,0,1)
conf_of b ${under[@]+"${under[@]}"} "FORCE=$P/texts.json" "FORCE_OUT=$P/b.out" "FORCE_REF=$P/a.out"
[ "$PROMPTS" != 0 ] || for s in 1 2; do conf_of c$s "FORCE=$P/texts.json" "FORCE_OUT=$P/c$s.out" "FORCE_REF=$P/a.out" NUDGE=2 "NUDGE_SEED=$((s - 1))"; done
cp "$OUT"/*.conf "$HOME/$D/"; cp "$TEXTS" "$OUT/texts.json"
ssh -n node0 "mkdir -p tfp/qual/kl && mkdir $D" || wrong "node0 not reached, or it has $D already: take another RUN_ID"
scp -q "$OUT"/*.conf "$OUT/texts.json" "$KDIR/drive.py" "node0:$D/" || { echo "node0 not reached" >&2; exit 1; }

export QOUT_ROOT=$OUT LOCK1_WAIT_S=${LOCK1_WAIT_S:-20} LOCK2_WAIT_S=${LOCK2_WAIT_S:-20} LOCK_TRIES=${LOCK_TRIES:-1} QLOCK_MAX_S=$((RUN_S + 1800))

# BOX: what a box runs, for its own processes by their recorded pids. A zombie is gone, whoever has yet to reap it.
# shellcheck disable=SC2016
BOX='alive() { local p; p=$(cat "$1" 2>/dev/null) && [ -n "$p" ] || return 1; case $(sed "s/.*) //" "/proc/$p/stat" 2>/dev/null) in ""|[ZX]*) return 1;; esac; }
starts() { for p in $(grep -lszxF "RUN_ID=$1" /proc/[0-9]*/environ 2>/dev/null); do p=${p#/proc/}; kill "${p%/environ}" 2>/dev/null; done; sleep 1; }
ends() { local i; alive "$1" && kill "$(cat "$1")"; for i in $(seq 1 "$2"); do alive "$1" || return 0; sleep 1; done; kill -KILL "$(cat "$1")"; sleep 1; ! alive "$1"; }
unit() { [ "$(systemctl --user show -p WorkingDirectory --value "$1" 2>/dev/null)" = "$2" ] || return 0
  systemctl --user stop "$1"; case $(systemctl --user show -p ActiveState --value "$1") in ""|inactive|failed) ;; *) return 1;; esac; }
unlock() { local i p  # (first who still waits for it, by its whole command)
  for i in 1 2 3 4 5; do p=$(grep -lszxF "$2" /proc/[0-9]*/cmdline 2>/dev/null); [ -n "$p" ] || break  # (its exit code tells of processes gone meanwhile)
    for p in $p; do p=${p#/proc/}; kill "${p%/cmdline}" 2>/dev/null; done; sleep 1; done
  if alive "$1" && [ "$(tr "\0" " " <"/proc/$(cat "$1")/cmdline")" = "sleep $3 " ]; then ends "$1" 5 || return 1; fi
  rm -f "$1"; }
'
box0() { local c=$BOX$1 q="'\\''"; ssh -o LogLevel=ERROR -n node0 "bash -c '${c//\'/$q}'"; }
box1() { bash -c "$BOX$1"; }
# (qual_lib.sh's, which take a zombie for a rank at work)
pids() { ql_pid0() { box0 "f=$QRUN0/rank0.pid; alive \$f && cat \$f"; }; ql_pid1() { box1 "f=$QRUN1/rank1.pid; alive \$f && cat \$f"; }; }

# stop_ranks: rank 0, then rank 1, seen gone. left0, left1: 1 when that could not be seen
stop_ranks() {
  local id; id=$(tr -dc '0-9A-Za-z' <<<"$QRUN" | tail -c 24)  # (serve_lib.sh's serve_unit)
  local u0=: u1=:
  if [ "$QUNIT" = 1 ]; then u0="unit tfp-rank0-$id $QRUN0" u1="unit tfp-rank1-$id $QRUN1"; fi
  left0=1 left1=1
  [ "$(SSH_S=200 box0 "starts $QRUN; ends $QRUN0/rank0.pid 120 && $u0 && echo gone" 2>>"$QOUT/driver.log" | tail -1)" = gone ] && left0=0
  # (rank 1 ends by itself when rank 0 is gone)
  [ "$(box1 "starts $QRUN; [ $left0 = 1 ] || for i in \$(seq 1 30); do alive $QRUN1/rank1.pid || break; sleep 1; done; ends $QRUN1/rank1.pid 120 && $u1 && echo gone" 2>>"$QOUT/driver.log" | tail -1)" = gone ] && left1=0
  return 0
}

# clean: on every way out of a run. Both ranks stopped and seen gone, then that box's lock given back and seen gone, a wait
# for it too. A box whose rank may still run keeps its lock (it ends by itself after QLOCK_MAX_S).
clean() {
  local rc=$? left0 left1 bad=()
  trap '' TERM INT HUP; trap - EXIT; set +e
  stop_ranks
  SCP_S=60 ql_copy_logs
  if [ $left0 = 0 ]; then
    [ "$(box0 "unlock $QLOCK0 'echo \$\$ > $QLOCK0; exec sleep $QLOCK_MAX_S' $QLOCK_MAX_S && echo free" 2>/dev/null)" = free ] || bad+=("node0: the GPU lock may still be held (its pid: $QLOCK0)")
  else bad+=("node0: rank 0 may still run, its GPU lock is kept (its pid: $QRUN0/rank0.pid)"); fi
  if [ $left1 = 0 ]; then
    [ "$(box1 "unlock $QLOCK1 'echo \$\$ > $QLOCK1; exec sleep $QLOCK_MAX_S' $QLOCK_MAX_S && echo free" 2>/dev/null)" = free ] || bad+=("node1: the GPU lock may still be held (its pid: $QLOCK1)")
  else bad+=("node1: rank 1 may still run, its GPU lock is kept (its pid: $QRUN1/rank1.pid)"); fi
  if [ ${#bad[@]} -gt 0 ]; then
    { echo; echo "CLEANUP FAILED after run $1. Look at these before you start your own server (run.sh's first lines say how):"; printf '  %s\n' "${bad[@]}"; } | tee -a "$QOUT/driver.log" >&2
    exit 1
  fi
  ql_log "both ranks stopped, locks released"
  exit "$rc"
}

# own_root: both ranks' RUN_ROOT, as each box reads the run's configuration, is this check's
own_root() {
  local q='set +eu; . "$c" >/dev/null 2>&1; eval "echo \"$RUN_ROOT\""'
  [ "$(box0 "RANK=0 c=$QCONF0; $q" | tail -1)" = "$QHOME0/$D/runs" ] && [ "$(box1 "RANK=1 c=$QCONF1; $q" | tail -1)" = "$HOME/$D/runs" ]
}

# one NAME: a server, its texts, its files brought here; everything stopped and released again
one() {
  set +m
  QCONF="\$HOME/$D/$1.conf" QRUN=kl-$RID-$1
  # shellcheck source=../qual/qual_lib.sh
  source "$KDIR/../qual/qual_lib.sh"; pids
  trap 'exit 1' INT TERM HUP
  [[ $QHOME0 = /* && $QHOME0 != *[[:space:]]* ]] || { echo "node0 not reached, or a space in its home's path" >&2; exit 1; }
  ql_init
  own_root || { echo "your configuration sets RUN_ROOT in a way the check cannot change: nothing was started" >&2; exit 1; }
  # shellcheck disable=SC1090
  QUNIT=$(source "$QCONF1" >/dev/null 2>&1; echo "${SPAWN_UNIT:-0}")
  local port="import socket; s = socket.socket(); s.settimeout(5); print('taken' if s.connect_ex(('127.0.0.1', $QPORT)) == 0 else 'free')"
  [ "$(box0 "python3 -c \"$port\"")" = free ] || { echo "something listens on node0's port $QPORT already, or python3 is missing there: nothing was started (KL_PORT takes another)" >&2; exit 1; }
  # shellcheck disable=SC2064
  trap "clean $1" EXIT
  ql_lock || { echo "the GPU locks are taken: is your own server still running?" >&2; exit 1; }
  ql_start || { echo "run $1 did not start: ~/${QOUT#"$HOME/"}/driver.log" >&2; exit 1; }
  [ -n "$(ql_pid0)" ] || { echo "run $1: port $QPORT answers, but rank 0 has ended: ~/${QOUT#"$HOME/"}/driver.log" >&2; exit 1; }
  outs=$D/$1.out; if [ "$PROMPTS" != 0 ] && [ "$1" = a ]; then outs+=,$D/c1.out,$D/c2.out; fi
  SSH_S=$RUN_S ssh -n node0 "python3 $D/drive.py http://127.0.0.1:$QPORT $D/texts.json $outs $(printf %q "$QNAME")" 2>&1 | tee "$OUT/$1.log" || exit 1
  local left0 left1; stop_ranks  # (rank 0 closes its files)
  [ $left0 = 0 ] || { echo "run $1: rank 0 was not seen to stop" >&2; exit 1; }
  for f in ${outs//,/ }; do scp -q "node0:$f" "node0:$f.full" "$OUT/" || exit 1; done
  exit 0
}

# a run has a process group of its own: a signal here ends what it waits for, and its own way out stops the servers
child=
ended() {
  trap '' TERM INT HUP
  echo "run.sh: $1; stopping the servers" >&2
  [ -z "$child" ] || { kill -TERM -- "-$child" 2>/dev/null; wait "$child"; }
  exit 1
}
trap 'ended "stopped by a signal"' TERM INT HUP
for x in "${runs[@]}"; do
  set -m; (one "$x") </dev/null & child=$!; set +m
  end=$((SECONDS + RUN_S))
  while kill -0 "$child" 2>/dev/null; do [ $SECONDS -lt $end ] || ended "run $x took more than $RUN_S seconds (RUN_S)"; sleep 1; done
  wait "$child"; rc=$?; child=
  [ $rc = 0 ] || { echo "run $x failed: nothing is compared" >&2; exit 1; }
done
python3 "$KDIR/$compare" "$OUT/a.out" "$OUT/b.out" "$OUT/c1.out" "$OUT/c2.out" --texts "$OUT/texts.json" --json "$OUT/report.json" | tee "$OUT/report.txt"
exit "${PIPESTATUS[0]}"
