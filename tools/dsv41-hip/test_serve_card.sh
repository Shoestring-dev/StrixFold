#!/bin/bash
# test_serve_card.sh [OLD_SERVE_LIB [CONF...]]: serve_lib.sh's CARD keys (decode rounds on an NVIDIA card; both ranks). With
# OLD_SERVE_LIB, another version of serve_lib.sh: that CARD=0 and no CARD at all resolve to its command lines and
# environment byte for byte, on this folder's serve.conf and every CONF.
set -u
here=$(cd "$(dirname "$0")" && pwd)
old=${1:-}
[ $# -gt 0 ] && shift
confs=("$here/serve.conf" "$@")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/deploy/ds-kit" "$tmp/deploy/native-hip/bin" "$tmp/home"
echo '{"commit": "70cfb8c"}' >"$tmp/deploy/DEPLOY.json"
for f in rope-plain-cos rope-plain-sin rope-compressed-cos rope-compressed-sin; do
  truncate -s $((1048576 * 128)) "$tmp/deploy/ds-kit/$f.f32"
done
pass=0 fail=0
export HOME=$tmp/home CARD=1 CARD_PREFILL=1 CARD_PORT=1 CARD_ENGINE_CPUS=9 # (the shell's own values: never read)

# resolve LIB CONF RANK KEY=VALUE... (appended to CONF); prints SERVE_ENV and SERVE_CMD one word a line, or the die.
# CHECK=1 in the shell: serve_card_check's result instead
resolve() {
  local lib=$1 conf=$2 rank=$3; shift 3
  { cat "$conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"; printf '%s\n' "$@"; } >"$tmp/serve.conf"
  (
    set -eo pipefail # as serve-rank0.sh and the container's rank script run it
    export TF_SERVE_CONF=$tmp/serve.conf
    # shellcheck source=serve_lib.sh
    source "$lib"
    serve_load "$rank"
    if [ -n "${CHECK:-}" ]; then
      if [ "$CARD" = 1 ]; then serve_card_check; fi
      echo checked
      exit 0
    fi
    serve_env
    serve_cmd
    printf 'ENV %s\n' "${SERVE_ENV[@]}"
    printf 'CMD %s\n' "${SERVE_CMD[@]}"
    echo "PIN $ENGINE_CPUS"
  ) 2>&1
}

ok() { pass=$((pass + 1)); echo "PASS $1"; }
bad() { fail=$((fail + 1)); echo "FAIL $1"; tail -n 20 <<<"$2" | sed 's/^/    /'; }

# (every case with REPLAY_FLOOR=1, which CARD=1 needs; a later REPLAY_FLOOR wins)
# check NAME WANT_STATUS PATTERN_PRESENT PATTERN_ABSENT RANK KEY=VALUE...: the resolution's exit status, a line it must
# print (grep -x; empty: none) and a line it must not print (grep -x; empty: none)
check() {
  local name=$1 want=$2 has=$3 hasnt=$4 rank=$5; shift 5
  local out st good=1
  out=$(resolve "$here/serve_lib.sh" "$here/serve.conf" "$rank" REPLAY_FLOOR=1 "$@"); st=$?
  if [ "$want" = 0 ] && [ "$st" != 0 ]; then good=0; fi
  if [ "$want" != 0 ] && [ "$st" = 0 ]; then good=0; fi
  if [ -n "$has" ] && ! grep -qxE -- "$has" <<<"$out"; then good=0; fi
  if [ -n "$hasnt" ] && grep -qxE -- "$hasnt" <<<"$out"; then good=0; fi
  if [ "$good" = 1 ]; then ok "$name"; else bad "$name (status $st)" "$out"; fi
}

w=$HOME/models/tf-port/inputs-tp2-c178a012/card/card2.bin # (beside the shipped bundle)
for r in 0 1; do
  check "a config written before the keys (rank $r)" 0 "ENV TF_DS_AUX=.*" ".*(CARD|card).*" $r "unset CARD"
  check "an empty CARD is off (rank $r)" 0 "ENV TF_DS_AUX=.*" ".*(CARD|card).*" $r CARD=
  check "nothing exported by default, the shell's own CARD ignored (rank $r)" 0 "ENV TF_DS_AUX=.*" ".*(CARD|card).*" $r
  check "CARD=0 exports nothing whatever the other keys say (rank $r)" 0 "ENV TF_DS_AUX=.*" ".*(CARD|card).*" $r CARD=0 CARD_LIB=x CARD_PORT=x CARD_SEND_CPU=1 HEAD_ARGMAX=check
  check "the switch on rank $r" 0 "ENV TF_DS_CARD=1" "" $r CARD=1
  check "the port's default on rank $r" 0 "ENV TF_DS_CARD_PORT=29652" "" $r CARD=1
  check "the sender's core on rank $r" 0 "ENV TF_DS_CARD_SEND_CPU=2" "" $r CARD=1
  check "the receiver's core on rank $r" 0 "ENV TF_DS_CARD_RECV_CPU=3" "" $r CARD=1
  check "the second sender's core on rank $r" 0 "ENV TF_DS_CARD_SEND_CPU2=4" "" $r CARD=1
  check "the second receiver's core on rank $r" 0 "ENV TF_DS_CARD_RECV_CPU2=5" "" $r CARD=1
  check "the engine's cores with the card on rank $r" 0 "PIN 0,1,8-17,24-31" "" $r CARD=1
  check "the engine's cores without it on rank $r" 0 "PIN 0-3" "" $r CARD=0 CARD_ENGINE_CPUS=4 ENGINE_CPUS=0-3
  check "CARD_PREFILL on rank $r" 0 "ENV TF_DS_CARD_PREFILL=1" "" $r CARD=1 CARD_PREFILL=1
  check "no CARD_PREFILL by default (rank $r)" 0 "ENV TF_DS_CARD=1" "ENV TF_DS_CARD_PREFILL=.*" $r CARD=1
  check "a config written before CARD_PREFILL (rank $r)" 0 "ENV TF_DS_CARD=1" "ENV TF_DS_CARD_PREFILL=.*" $r CARD=1 "unset CARD_PREFILL"
  check "an empty CARD_PREFILL is off (rank $r)" 0 "ENV TF_DS_CARD=1" "ENV TF_DS_CARD_PREFILL=.*" $r CARD=1 CARD_PREFILL=
  check "CARD_PREFILL=1 without the card refused on rank $r" 1 ".*CARD_PREFILL=1 needs CARD=1.*" "" $r CARD=0 CARD_PREFILL=1
  check "CARD_PREFILL=0 without the card (rank $r)" 0 "ENV TF_DS_AUX=.*" ".*(CARD|card).*" $r CARD=0 CARD_PREFILL=0
  check "CARD_PREFILL with PREFILL_INDEX_ROWS=check refused on rank $r" 1 ".*cannot run PREFILL_INDEX_ROWS=check.*" "" $r CARD=1 CARD_PREFILL=1 PREFILL_INDEX_ROWS=check
  check "PREFILL_INDEX_ROWS=check with the card alone (rank $r)" 0 "ENV TF_DS_PREFILL_INDEX_ROWS=check" "" $r CARD=1 PREFILL_INDEX_ROWS=check
  check "CARD_PREFILL with chunks of 4096 refused on rank $r" 1 ".*takes PREFILL_CHUNK_ROWS=2048.*" "" $r CARD=1 CARD_PREFILL=1 PREFILL_CHUNK_ROWS=4096
  check "CARD_PREFILL with chunks of 2048 (rank $r)" 0 "ENV TF_DS_CARD_PREFILL=1" "" $r CARD=1 CARD_PREFILL=1 PREFILL_CHUNK_ROWS=2048
  check "EDIT refused on rank $r" 1 ".*cannot serve EDIT's weights.*" "" $r CARD=1 EDIT=/x
done
check "the driver's library on rank 0" 0 "ENV TF_DS_CARD_LIB=libcuda.so.1" "" 0 CARD=1
check "a library's path" 0 "ENV TF_DS_CARD_LIB=$HOME/libcuda.so.1" "" 0 CARD=1 "CARD_LIB='\$HOME/libcuda.so.1'"
check "a relative library path refused" 1 ".*CARD_LIB must be a library's name or an absolute path, not lib/libcuda.so.1.*" "" 0 CARD=1 CARD_LIB=lib/libcuda.so.1
check "the weight file on rank 0" 0 "ENV TF_DS_CARD_WEIGHTS=$w" "" 0 CARD=1
check "neither on rank 1" 0 "ENV TF_DS_CARD=1" "ENV TF_DS_CARD_(LIB|WEIGHTS)=.*" 1 CARD=1
check "a weight file of the config's" 0 "ENV TF_DS_CARD_WEIGHTS=$HOME/c.bin" "" 0 CARD=1 "CARD_WEIGHTS='\$HOME/c.bin'"
check "a relative weight file refused" 1 ".*CARD_WEIGHTS must be an absolute path.*" "" 0 CARD=1 CARD_WEIGHTS=c.bin
check "a port of the config's" 0 "ENV TF_DS_CARD_PORT=29700" "" 1 CARD=1 CARD_PORT=29700
check "the transport's port refused" 1 ".*among the transport's ports.*" "" 0 CARD=1 CARD_PORT=29637
check "the control port refused" 1 ".*among the transport's ports.*" "" 0 CARD=1 CARD_PORT=29620
check "a bad port refused" 1 ".*CARD_PORT must be a port.*" "" 0 CARD=1 CARD_PORT=70000
check "digests and a trace of the rounds with prompts on the card" 0 "ENV TF_DS_ROUND_LOGITS_SHA=1" "" 0 CARD=1 CARD_PREFILL=1 ROUND_LOGITS_SHA=1 TRACE_ROUNDS=2
check "CARD_PREFILL=yes refused" 1 ".*CARD_PREFILL must be 0 or 1.*" "" 0 CARD=1 CARD_PREFILL=yes
check "CARD=2 refused" 1 ".*CARD must be 0 or 1.*" "" 0 CARD=2
check "cores of the config's" 0 "ENV TF_DS_CARD_RECV_CPU2=21" "" 1 CARD=1 CARD_SEND_CPU=4 CARD_RECV_CPU=20 CARD_SEND_CPU2=5 CARD_RECV_CPU2=21 CARD_ENGINE_CPUS=0-3,8-19,24-31
check "an engine list of the config's" 0 "PIN 0-3,8-19,24-31" "" 1 CARD=1 CARD_SEND_CPU=4 CARD_RECV_CPU=20 CARD_SEND_CPU2=5 CARD_RECV_CPU2=21 CARD_ENGINE_CPUS=0-3,8-19,24-31
check "an engine core refused" 1 ".*CARD_SEND_CPU 12 is one of CARD_ENGINE_CPUS.*" "" 0 CARD=1 CARD_SEND_CPU=12
check "an engine core refused for the second cable" 1 ".*CARD_RECV_CPU2 12 is one of CARD_ENGINE_CPUS.*" "" 0 CARD=1 CARD_RECV_CPU2=12
check "a proxy core refused" 1 ".*CARD_RECV_CPU 6 is a proxy thread's core.*" "" 0 CARD=1 CARD_RECV_CPU=6
bulk="TRANSPORT=rdma RDMA_DEV0=a RDMA_DEV1=b RDMA_DEV0_2=c RDMA_DEV1_2=d COLL_BULK=rdma_dmabuf COLL_BULK_PROGRESS=worker"
check "the bulk worker's core refused" 1 ".*CARD_SEND_CPU 5 is the bulk worker's core.*" "" 0 CARD=1 $bulk COLL_BULK_CPU=5 CARD_SEND_CPU=5 CARD_RECV_CPU2=3 CARD_RECV_CPU=4 CARD_SEND_CPU2=2
check "that core free without the worker" 0 "ENV TF_DS_CARD_RECV_CPU2=5" "" 0 CARD=1 COLL_BULK_CPU=5
check "one core for two threads refused" 1 ".*CARD_SEND_CPU2 3 is another link thread's core.*" "" 0 CARD=1 CARD_SEND_CPU2=3
check "a bad engine list refused" 1 ".*must be a taskset list.*" "" 0 CARD=1 CARD_ENGINE_CPUS=0-
check "a range that runs backwards refused" 1 ".*9-8 runs backwards.*" "" 0 CARD=1 CARD_ENGINE_CPUS=0,9-8
check "four ports that reach the control port refused" 1 ".*29617 to 29620 is among the transport's ports.*" "" 0 CARD=1 CARD_PORT=29617
check "the server's port refused" 1 ".*holds SERVE_PORT 18731.*" "" 0 CARD=1 SERVE_PORT=18731 CARD_PORT=18730
for k in 29633 29651; do check "CARD_PORT=$k: one port in the data ports refused" 1 ".*among the transport's ports.*" "" 0 CARD=1 CARD_PORT=$k; done
for k in 29632 29652; do check "CARD_PORT=$k: right beside the data ports" 0 "ENV TF_DS_CARD_PORT=$k" "" 0 CARD=1 CARD_PORT=$k; done
check "data ports below: the control port refused" 1 ".*among the transport's ports.*" "" 0 CARD=1 TP_DATA_PORT=29500 CARD_PORT=29620
check "data ports below: their own refused" 1 ".*among the transport's ports.*" "" 0 CARD=1 TP_DATA_PORT=29500 CARD_PORT=29515
check "data ports below: between the two" 0 "ENV TF_DS_CARD_PORT=29516" "" 0 CARD=1 TP_DATA_PORT=29500 CARD_PORT=29516
check "data ports far above: the default port" 0 "ENV TF_DS_CARD_PORT=29652" "" 0 CARD=1 TP_DATA_PORT=40000
check "data ports far above: their own refused" 1 ".*among the transport's ports.*" "" 0 CARD=1 TP_DATA_PORT=40000 CARD_PORT=39997
mkdir "$tmp/long" # (RoPE tables longer than the index kernels take)
for f in "$tmp"/deploy/ds-kit/rope-*; do truncate -s $((3145728 * 128)) "$tmp/long/${f##*/}"; done
check "CONTEXT=2097154 refused" 1 ".*a CONTEXT of at most 2097152, not 2097154" "" 1 CARD=1 CONTEXT=2097154 POOL= "DS_KIT='$tmp/long'"
check "CONTEXT=2097152" 0 "ENV TF_DS_POOL=2097152" "" 0 CARD=1 CONTEXT=2097152 POOL= "DS_KIT='$tmp/long'"
check "an odd POOL refused" 1 ".*needs an even POOL .*" "" 1 CARD=1 CONTEXT=8192 POOL=8193
check "an odd CONTEXT without POOL refused" 1 ".*needs an even POOL .*" "" 0 CARD=1 CONTEXT=8193 POOL=
check "an odd CONTEXT in an even POOL" 0 "ENV TF_DS_POOL=8194" "" 0 CARD=1 CONTEXT=8193 POOL=8194
check "a bad core refused" 1 ".*CARD_SEND_CPU must be a core number.*" "" 0 CARD=1 CARD_SEND_CPU=a
check "WORLD=1 refused" 1 ".*TP2 pair.*" "" 0 CARD=1 WORLD=1
check "STREAMS=17 refused" 1 ".*at most 16 STREAMS.*" "" 0 CARD=1 STREAMS=17
check "ROUND_ROWS=17 refused" 1 ".*at most 16 ROUND_ROWS.*" "" 0 CARD=1 ROUND_ROWS=17 GRAPHS=0
for k in HEAD_ARGMAX INDEX_TILE_SELECT ROUND_INDEX_ROWS DENSE_FUSE; do
  check "$k=check refused" 1 ".*CARD=1 cannot run $k=check.*" "" 1 CARD=1 $k=check
  check "$k=1 kept" 0 "ENV TF_DS_$k=1" "" 0 CARD=1 $k=1
done
check "a round's digests kept" 0 "ENV TF_DS_ROUND_LOGITS_SHA=1" "" 0 CARD=1 ROUND_LOGITS_SHA=1
check "a round's trace kept" 0 "ENV TF_DS_TRACE_ROUNDS=2" "" 0 CARD=1 TRACE_ROUNDS=2
for v in /x 0; do check "WINDOW_LOGITS=$v refused" 1 ".*CARD=1 cannot run WINDOW_LOGITS.*" "" 0 CARD=1 WINDOW_LOGITS=$v; done
check "REPLAY_FLOOR=0 refused on rank 0" 1 ".*CARD=1 needs REPLAY_FLOOR=1, not 0.*" "" 0 CARD=1 REPLAY_FLOOR=0
check "REPLAY_FLOOR=0 refused on rank 1" 1 ".*CARD=1 needs REPLAY_FLOOR=1, not 0.*" "" 1 CARD=1 REPLAY_FLOOR=0
check "REPLAY_FLOOR=0 as before with CARD=0" 0 "ENV TF_DS_REPLAY_FLOOR=0" "" 0 REPLAY_FLOOR=0
check "the prompt's digests kept" 0 "ENV TF_DS_LOGITS_SHA=1" "" 0 CARD=1 LOGITS_SHA=1

# what rank 0 needs on its box, each missing thing named before anything starts
export CHECK=1
bin=$tmp/deploy/native-hip/bin/tensorfold-native
echo "no card in it" >"$bin"
check "rank 1 needs no card" 0 "checked" "" 1 CARD=1
check "a server without the card's kernels named" 1 ".*built with the card's kernels.*" "" 0 CARD=1
echo "cuInit" >"$bin"
check "no driver library named" 1 ".*does not load here: CARD_LIB $tmp/lib.*" "" 0 CARD=1 "CARD_LIB=$tmp/lib"
echo "no library" >"$tmp/lib"
check "a file that is no library named" 1 ".*does not load here: CARD_LIB $tmp/lib.*" "" 0 CARD=1 "CARD_LIB=$tmp/lib"
# (libc stands in for the driver's: a name the loader finds)
check "no weight file named" 1 ".*not readable here: CARD_WEIGHTS $w" "" 0 CARD=1 CARD_LIB=libc.so.6
mkdir -p "${w%/*}"; touch "$w"
if [ -w /dev/nvidia0 ] && [ -w /dev/nvidiactl ] && [ -w /dev/nvidia-uvm ]; then
  check "all there" 0 "checked" "" 0 CARD=1 CARD_LIB=libc.so.6
else
  check "no device named" 1 ".*CARD=1 needs /dev/nvidia.*" "" 0 CARD=1 CARD_LIB=libc.so.6
fi
unset CHECK

if [ -n "$old" ]; then
  for conf in "${confs[@]}"; do for r in 0 1; do for off in "unset CARD" CARD=0; do
    # one conf's bytes for both, so TF_DS_CONF (its sha256) is the same too; the old version reads CARD as nothing
    a=$(resolve "$old" "$conf" $r "$off"); sa=$?
    b=$(resolve "$here/serve_lib.sh" "$conf" $r "$off"); sb=$?
    name="byte for byte the old one's: ${conf##*/} rank $r $off"
    if [ "$sa" = 0 ] && [ "$sb" = 0 ] && [ "$a" = "$b" ]; then ok "$name ($(wc -l <<<"$b") words)"; else bad "$name (status $sa, $sb)" "$(diff <(echo "$a") <(echo "$b"))"; fi
  done; done; done
fi
echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
