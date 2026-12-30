#!/bin/bash
# test_serve_kl.sh: serve_lib.sh's keys for the KL check (docs/KL-CHECK.md): FORCE, FORCE_OUT and FORCE_REF to rank 0 only,
# NUDGE, NUDGE_SEED and PREFILL_KL to both, nothing when unset, and never for a server that people use. Host only. Exit 0 when every case passes.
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

# resolve KEY=VALUE... (appended to serve.conf) for RANK; prints SERVE_ENV and SERVE_CMD one word a line, or the die
resolve() {
  local rank=$1; shift
  { cat "$here/serve.conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"; printf '%s\n' "$@"; } >"$tmp/serve.conf"
  (
    export TF_SERVE_CONF=$tmp/serve.conf
    # shellcheck source=serve_lib.sh
    source "$here/serve_lib.sh"
    serve_load "$rank"
    serve_env
    if [ "$rank" = 1 ]; then serve_lanes_cmd; fi
    printf 'ENV %s\n' "${SERVE_ENV[@]}"
    [ "$rank" = 1 ] && printf 'CMD %s\n' "${SERVE_CMD[@]}"
    exit 0
  ) 2>&1
}

# check NAME WANT_STATUS PATTERN_PRESENT PATTERN_ABSENT RANK KEY=VALUE...: the resolution's exit status, a line it must
# print (grep -x; empty: none) and a line it must not print (grep -x; empty: none)
check() {
  local name=$1 want=$2 has=$3 hasnt=$4 rank=$5; shift 5
  local out st ok=1
  out=$(resolve "$rank" "$@"); st=$?
  if [ "$want" = 0 ] && [ "$st" != 0 ]; then ok=0; fi
  if [ "$want" != 0 ] && [ "$st" = 0 ]; then ok=0; fi
  if [ -n "$has" ] && ! grep -qxE -- "$has" <<<"$out"; then ok=0; fi
  if [ -n "$hasnt" ] && grep -qxE -- "$hasnt" <<<"$out"; then ok=0; fi
  if [ "$ok" = 1 ]; then
    pass=$((pass + 1)); echo "PASS $name"
  else
    fail=$((fail + 1)); echo "FAIL $name (status $st)"; sed 's/^/    /' <<<"$out" | tail -n 20
  fi
}


for r in 0 1; do
  check "nothing by default (rank $r)" 0 "ENV TF_DS_AUX=hip" "ENV TF_DS_(FORCE|NUDGE|PREFILL_KL).*" "$r"
  check "empty exports nothing (rank $r)" 0 "ENV TF_DS_AUX=hip" "ENV TF_DS_(FORCE|NUDGE|PREFILL_KL).*" "$r" FORCE= FORCE_OUT= FORCE_REF= NUDGE= NUDGE_SEED= PREFILL_KL=
  check "NUDGE=0 is off (rank $r)" 0 "ENV TF_DS_AUX=hip" "ENV TF_DS_NUDGE.*" "$r" NUDGE=0 SERVE_HOST=0.0.0.0
  check "NUDGE (rank $r)" 0 "ENV TF_DS_NUDGE=2" "" "$r" NUDGE=2
  check "NUDGE=same (rank $r)" 0 "ENV TF_DS_NUDGE=same" "" "$r" NUDGE=same
  check "NUDGE's seed is 0 (rank $r)" 0 "ENV TF_DS_NUDGE_SEED=0" "" "$r" NUDGE=1
  check "NUDGE_SEED (rank $r)" 0 "ENV TF_DS_NUDGE_SEED=65535" "" "$r" NUDGE=1 NUDGE_SEED=65535
  check "NUDGE on an open address refused (rank $r)" 1 ".*NUDGE is a test setting: it needs SERVE_HOST=127.0.0.1.*" "" "$r" NUDGE=1 SERVE_HOST=0.0.0.0
  check "PREFILL_KL (rank $r)" 0 "ENV TF_DS_PREFILL_KL=-,0,65535" "" "$r" PREFILL_KL=-,0,65535 FORCE=/t FORCE_OUT=/a,/b,/c
  check "PREFILL_KL plants an error (rank $r)" 0 "ENV TF_DS_PREFILL_KL=e7:0:2048:64" "" "$r" PREFILL_KL=e7:0:2048:64 FORCE=/t FORCE_OUT=/a FORCE_REF=/r
  check "PREFILL_KL on an open address refused (rank $r)" 1 ".*PREFILL_KL is a test setting: it needs SERVE_HOST=127.0.0.1.*" "" "$r" PREFILL_KL=- FORCE=/t FORCE_OUT=/o SERVE_HOST=0.0.0.0
  check "FORCE on an open address refused (rank $r)" 1 ".*FORCE is a test setting: it needs SERVE_HOST=127.0.0.1.*" "" "$r" FORCE=/t FORCE_OUT=/o SERVE_HOST=0.0.0.0
done
check "FORCE, its path expanded" 0 "ENV TF_DS_FORCE=$HOME/t.json" "ENV TF_DS_FORCE_REF.*" 0 "FORCE='\$HOME/t.json'" FORCE_OUT=/o
check "FORCE, a command in its path stays text" 0 'ENV TF_DS_FORCE=/t\$\(touch .*/ran\)' "" 0 "FORCE='/t\$(touch $tmp/ran)'" FORCE_OUT=/o
[ ! -e "$tmp/ran" ] || { fail=$((fail + 1)); echo "FAIL the command in FORCE's path ran"; }
check "FORCE_OUT" 0 "ENV TF_DS_FORCE_OUT=/o" "" 0 FORCE=/t FORCE_OUT=/o
check "FORCE_REF" 0 "ENV TF_DS_FORCE_REF=/a" "" 0 FORCE=/t FORCE_OUT=/o FORCE_REF=/a
check "FORCE not on rank 1" 0 "ENV TF_DS_AUX=hip" "ENV TF_DS_FORCE.*" 1 FORCE=/t FORCE_OUT=/o FORCE_REF=/a
check "FORCE without FORCE_OUT refused" 1 ".*FORCE and FORCE_OUT go together.*" "" 0 FORCE=/t
check "FORCE_REF alone refused" 1 ".*FORCE and FORCE_OUT go together.*" "" 0 FORCE_REF=/a
check "a relative path refused" 1 ".*FORCE_OUT must be an absolute path.*" "" 0 FORCE=/t FORCE_OUT=o
check "FORCE_REF = FORCE_OUT refused" 1 ".*FORCE_REF is FORCE_OUT.*" "" 0 FORCE=/t FORCE_OUT=/o FORCE_REF=/o
check "NUDGE=3 refused" 1 ".*NUDGE must be 1, 2, same or empty.*" "" 0 NUDGE=3
check "NUDGE_SEED=65536 refused" 1 ".*NUDGE_SEED must be 0 to 65535.*" "" 0 NUDGE=1 NUDGE_SEED=65536
check "NUDGE_SEED=x refused" 1 ".*NUDGE_SEED must be 0 to 65535.*" "" 1 NUDGE=1 NUDGE_SEED=x
check "several FORCE_OUT" 0 "ENV TF_DS_FORCE_OUT=/a,/b" "" 0 PREFILL_KL=-,1 FORCE=/t FORCE_OUT=/a,/b
check "several FORCE_OUT without PREFILL_KL refused" 1 ".*several files with PREFILL_KL only.*" "" 0 FORCE=/t FORCE_OUT=/a,/b
check "too few FORCE_OUT refused" 1 ".*needs a file in FORCE_OUT for every entry.*" "" 0 PREFILL_KL=-,1 FORCE=/t FORCE_OUT=/a
check "an empty name in FORCE_OUT refused" 1 ".*FORCE_OUT must be absolute paths.*" "" 0 PREFILL_KL=-,1 FORCE=/t FORCE_OUT=/a,
check "PREFILL_KL without FORCE refused" 1 ".*PREFILL_KL needs FORCE and FORCE_OUT.*" "" 1 PREFILL_KL=-
check "PREFILL_KL with the disk tier refused" 1 ".*PREFILL_KL needs PROMPT_DISK_GIB=0.*" "" 0 PREFILL_KL=- FORCE=/t FORCE_OUT=/o PROMPT_CACHE_GIB=2 PROMPT_DISK_GIB=8
for v in x -, ,- e7:0:2048 e7:0:2048:64:1 "'- 1'"; do
  check "PREFILL_KL=$v refused" 1 ".*PREFILL_KL is a list of.*" "" 0 "PREFILL_KL=$v" FORCE=/t FORCE_OUT=/o
done
FORCE=/t FORCE_OUT=/o NUDGE=1 PREFILL_KL=- check "the shell's own FORCE, NUDGE and PREFILL_KL are not read" 0 "ENV TF_DS_AUX=hip" "ENV TF_DS_(FORCE|NUDGE|PREFILL_KL).*" 0

# in the deployment's own serve.conf: a copy of the tools' folder, the key in its serve.conf
mkdir "$tmp/tools"; cp "$here/serve_lib.sh" "$tmp/tools/"
for k in NUDGE=2 "FORCE=/t FORCE_OUT=/o" "PREFILL_KL=- FORCE=/t FORCE_OUT=/o"; do
  # shellcheck disable=SC2086
  { cat "$here/serve.conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"; printf '%s\n' $k; } >"$tmp/tools/serve.conf"
  out=$(unset TF_SERVE_CONF; source "$tmp/tools/serve_lib.sh"; serve_load 0 2>&1)
  if grep -q "is a test setting: not in the deployment's own serve.conf" <<<"$out"; then
    pass=$((pass + 1)); echo "PASS $k in the deployment's serve.conf refused"
  else
    fail=$((fail + 1)); echo "FAIL $k in the deployment's serve.conf was taken: $out"
  fi
  # the same file under other names
  mv "$tmp/tools/serve.conf" "$tmp/real.conf"; ln -sf "$tmp/real.conf" "$tmp/tools/serve.conf"; ln -sfn "$tmp/tools" "$tmp/link"
  for c in "$tmp/tools/serve.conf" "$tmp/real.conf" "$tmp/link/serve.conf"; do
    out=$(export TF_SERVE_CONF=$c; source "$tmp/tools/serve_lib.sh"; serve_load 0 2>&1)
    if grep -q "is a test setting: not in the deployment's own serve.conf" <<<"$out"; then
      pass=$((pass + 1)); echo "PASS $k in the deployment's serve.conf refused as ${c#"$tmp/"}"
    else
      fail=$((fail + 1)); echo "FAIL $k in the deployment's serve.conf was taken as ${c#"$tmp/"}: $out"
    fi
  done
  rm "$tmp/tools/serve.conf"
done
echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
