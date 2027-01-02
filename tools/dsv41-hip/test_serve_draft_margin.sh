#!/bin/bash
# test_serve_draft_margin.sh: serve_lib.sh's DRAFT_MARGIN key (0 or 1; TF_DS_DRAFT_MARGIN=1 to both ranks when on, nothing
# when off). Host only: serve.conf with its paths pointed at a scratch deploy, resolved in a subshell per case.
# Run: tools/dsv41-hip/test_serve_draft_margin.sh (exit 0 when every case passes).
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
  check "off by default (rank $r)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_DRAFT_MARGIN.*' "$r"
  check "a conf written before the key: off (rank $r)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_DRAFT_MARGIN.*' "$r" 'unset DRAFT_MARGIN'
  check "DRAFT_MARGIN=0 exports nothing (rank $r)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_DRAFT_MARGIN.*' "$r" DRAFT_MARGIN=0
  check "DRAFT_MARGIN=1 reaches rank $r" 0 'ENV TF_DS_DRAFT_MARGIN=1' '' "$r" DRAFT_MARGIN=1
done
for v in 2 yes; do check "DRAFT_MARGIN=$v refused" 1 ".*DRAFT_MARGIN must be 0 or 1, not $v" 'ENV .*' 0 DRAFT_MARGIN=$v; done
# one conf, two modes (serve.conf is sourced with RANK set): what the engines' handshake must refuse
for on in 0 1; do
  split="case \${RANK:-} in $on) DRAFT_MARGIN=1;; *) DRAFT_MARGIN=0;; esac"
  check "on at rank $on alone: rank $on" 0 'ENV TF_DS_DRAFT_MARGIN=1' '' "$on" "$split"
  check "on at rank $on alone: rank $((1 - on))" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_DRAFT_MARGIN.*' "$((1 - on))" "$split"
done

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
