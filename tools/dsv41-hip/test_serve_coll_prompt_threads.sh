#!/bin/bash
# serve_lib.sh's COLL_PROMPT_THREADS and COLL_PROMPT_CPU keys: 2 reaches both ranks with its core, 1 exports nothing (host only; exit 0 = all pass)
set -u
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/deploy/ds-kit"
echo '{"commit": "70cfb8c"}' >"$tmp/deploy/DEPLOY.json"
for f in rope-plain-cos rope-plain-sin rope-compressed-cos rope-compressed-sin; do
  truncate -s $((16384 * 128)) "$tmp/deploy/ds-kit/$f.f32"
done
pass=0 fail=0

# check NAME STATUS WANT RANK KEY=VALUE...: WANT = SERVE_ENV's TF_COLL_PROMPT_* (status 0), or the refusal's text
check() {
  local name=$1 want=$2 has=$3 rank=$4 st ok=1; shift 4
  { cat "$here/serve.conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"; printf '%s\n' "$@"; } >"$tmp/serve.conf"
  out=$( (
    export TF_SERVE_CONF=$tmp/serve.conf
    # shellcheck source=serve_lib.sh
    source "$here/serve_lib.sh"
    serve_load "$rank"
    [ -z "${ONLINE:-}" ] || { echo "$ONLINE" >"$tmp/online"; SERVE_CPU_ONLINE=$tmp/online; serve_prompt_cpu_check; }
    serve_env
    printf 'ENV %s\n' "${SERVE_ENV[@]}"
    exit 0
  ) 2>&1 ); st=$?
  if [ "$want" = 0 ]; then
    { [ "$st" = 0 ] && grep -q '^ENV TF_DS_AUX=' <<<"$out" &&
      [ "$(sed -n 's/^ENV \(TF_COLL_PROMPT_\)/\1/p' <<<"$out" | paste -sd' ')" = "$has" ]; } || ok=0
  else
    { [ "$st" != 0 ] && grep -q -- "$has" <<<"$out"; } || ok=0
  fi
  if [ "$ok" = 1 ]; then
    pass=$((pass + 1)); echo "PASS $name"
  else
    fail=$((fail + 1)); echo "FAIL $name (status $st)"; sed 's/^/    /' <<<"$out" | tail -n 20
  fi
}

for rank in 0 1; do
  two="TF_COLL_PROMPT_THREADS=2 TF_COLL_PROMPT_CPU"
  check "off by default (rank $rank)" 0 '' $rank
  check "1 is off (rank $rank)" 0 '' $rank COLL_PROMPT_THREADS=1 COLL_PROMPT_CPU=9
  check "empty is off (rank $rank)" 0 '' $rank COLL_PROMPT_THREADS=
  check "2 (rank $rank)" 0 "$two=23" $rank COLL_PROMPT_THREADS=2
  check "2 with a core (rank $rank)" 0 "$two=22" $rank COLL_PROMPT_THREADS=2 COLL_PROMPT_CPU=22
  check "2 over tcp_host (rank $rank)" 0 "$two=23" $rank COLL_KIND=host GRAPHS=0 COLL_PIECE_KIB=0 COLL_PROMPT_THREADS=2
  check "an engine core refused (rank $rank)" 1 "is one of the engine's cores" $rank COLL_PROMPT_THREADS=2 COLL_PROMPT_CPU=9
  check "a proxy's core refused (rank $rank)" 1 "is COLL_PROXY_CPU2's core" $rank COLL_PROMPT_THREADS=2 COLL_PROMPT_CPU=7
  check "one cable refused (rank $rank)" 1 "needs the second cable" $rank TP_STRIPE= COLL_PROXY_STRIPE_KIB=0 COLL_PROMPT_THREADS=2
  check "the first proxy's core refused (rank $rank)" 1 "is COLL_PROXY_CPU's core" $rank COLL_PROMPT_THREADS=2 COLL_PROMPT_CPU=6
  check "unpinned ranks take any core but a proxy's (rank $rank)" 0 "$two=9" $rank ENGINE_CPUS= COLL_PROMPT_THREADS=2 COLL_PROMPT_CPU=9
  check "leading zeros are the same core (rank $rank)" 0 "$two=9" $rank ENGINE_CPUS=10-12 COLL_PROMPT_THREADS=2 COLL_PROMPT_CPU=009
  check "a proxy's core written 07 (rank $rank)" 1 "is COLL_PROXY_CPU2's core" $rank COLL_PROXY_CPU2=07 COLL_PROMPT_THREADS=2 COLL_PROMPT_CPU=7
  check "a proxy's core written 00007 (rank $rank)" 1 "is COLL_PROXY_CPU2's core" $rank COLL_PROXY_CPU2=00007 COLL_PROMPT_THREADS=2 COLL_PROMPT_CPU=7
  check "the thread's core written 00007 (rank $rank)" 1 "is COLL_PROXY_CPU2's core" $rank COLL_PROMPT_THREADS=2 COLL_PROMPT_CPU=00007
  check "an engine list with 00009 (rank $rank)" 1 "is one of the engine's cores" $rank ENGINE_CPUS=00009-00011 COLL_PROMPT_THREADS=2 COLL_PROMPT_CPU=9
  check "the second proxy's core is free when it does not run (rank $rank)" 0 "$two=7" $rank COLL_PROXY_STRIPE_KIB=0 COLL_PROMPT_THREADS=2 COLL_PROMPT_CPU=7
  ONLINE=none check "a list of cores nobody can read is said (rank $rank)" 0 "$two=23" $rank COLL_PROMPT_THREADS=2
  grep -q "NOT checked that core COLL_PROMPT_CPU 23 exists" <<<"$out" && pass=$((pass + 1)) || { fail=$((fail + 1)); echo "FAIL no word of it (rank $rank)"; }
  check "a stride with the core (rank $rank)" 1 "is one of the engine's cores" $rank ENGINE_CPUS=0-5,9-31:2 COLL_PROMPT_THREADS=2
  check "a stride around the core (rank $rank)" 0 "$two=23" $rank ENGINE_CPUS=0-5,8-31:2 COLL_PROMPT_THREADS=2
  check "a list that is none refused (rank $rank)" 1 "is not a taskset list" $rank ENGINE_CPUS=5-2 COLL_PROMPT_THREADS=2
  check "no proxy threads with tcp_host (rank $rank)" 0 "$two=7" $rank COLL_KIND=host GRAPHS=0 COLL_PIECE_KIB=0 COLL_PROMPT_THREADS=2 COLL_PROMPT_CPU=7
  check "bulk RDMA refused (rank $rank)" 1 "does nothing with COLL_BULK=rdma_dma" $rank COLL_BULK=rdma_dma COLL_PROMPT_THREADS=2
  check "legacy bulk is tcp_host's (rank $rank)" 0 "$two=23" $rank COLL_BULK=legacy TRANSPORT=rdma COLL_PROXY_STRIPE_KIB=16 RDMA_DEV0=a RDMA_DEV1=a RDMA_DEV0_2=b RDMA_DEV1_2=b COLL_PROMPT_THREADS=2
  ONLINE=0-31 check "a core this box has (rank $rank)" 0 "$two=23" $rank COLL_PROMPT_THREADS=2
  ONLINE=0-15 check "a core this box does not have refused (rank $rank)" 1 "is not a core of" $rank COLL_PROMPT_THREADS=2
  check "a bad core refused (rank $rank)" 1 "must be a core number" $rank COLL_PROMPT_THREADS=2 COLL_PROMPT_CPU=-1
  for v in 0 3 on; do check "COLL_PROMPT_THREADS=$v refused (rank $rank)" 1 "must be 1 or 2 (empty: 1), not $v" $rank COLL_PROMPT_THREADS=$v; done
done

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
