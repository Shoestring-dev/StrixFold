#!/bin/bash
# test_serve_draft_head_rows.sh: serve_lib.sh's DRAFT_HEAD_ROWS key (0, 1 or check; TF_DS_DRAFT_HEAD_ROWS to both ranks
# when on, nothing when off). Host only: serve.conf with its paths pointed at a scratch deploy, resolved per case.
# Run: tools/dsv41-hip/test_serve_draft_head_rows.sh (exit 0 when every case passes).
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
  check "off by default (rank $r)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_DRAFT_HEAD_ROWS.*' "$r"
  check "a conf written before the key: off (rank $r)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_DRAFT_HEAD_ROWS.*' "$r" 'unset DRAFT_HEAD_ROWS'
  check "DRAFT_HEAD_ROWS=0 exports nothing (rank $r)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_DRAFT_HEAD_ROWS.*' "$r" DRAFT_HEAD_ROWS=0
  for v in 1 check; do check "DRAFT_HEAD_ROWS=$v reaches rank $r" 0 "ENV TF_DS_DRAFT_HEAD_ROWS=$v" '' "$r" DRAFT_HEAD_ROWS=$v; done
done
for v in 2 yes; do check "DRAFT_HEAD_ROWS=$v refused" 1 ".*DRAFT_HEAD_ROWS must be 0, 1, or check, not $v" 'ENV .*' 0 DRAFT_HEAD_ROWS=$v; done
check "DRAFT_HEAD_ROWS=1 with 9 streams allowed" 0 'ENV TF_DS_DRAFT_HEAD_ROWS=1' '' 0 DRAFT_HEAD_ROWS=1 STREAMS=9
check "DRAFT_HEAD_ROWS=check with 9 streams refused" 1 '.*DRAFT_HEAD_ROWS=check takes at most 8 STREAMS, not 9' 'ENV .*' 0 DRAFT_HEAD_ROWS=check STREAMS=9

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
