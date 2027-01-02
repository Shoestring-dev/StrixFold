#!/bin/bash
# test_serve_non_bos_guard.sh: serve_lib.sh's NON_BOS_GUARD key (empty, 0 or 1; TF_DS_NON_BOS_GUARD to both
# ranks when set, nothing when empty). Host only: serve.conf with its paths pointed at a scratch deploy (DEPLOY.json and
# sparse RoPE tables), resolved by serve_load + serve_env in a subshell per case.
# Run: tools/dsv41-hip/test_serve_non_bos_guard.sh (exit 0 when every case passes).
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

# check NAME WANT_STATUS WANT RANK KEY=VALUE...: the exit status of serve_env on serve.conf plus those keys, and the
# TF_DS_NON_BOS_GUARD words of SERVE_ENV (status 0) or a pattern of the refusal
check() {
  local name=$1 want=$2 has=$3 rank=$4 out st ok=1; shift 4
  { cat "$here/serve.conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"; printf '%s\n' "$@"; } >"$tmp/serve.conf"
  out=$( (
    export TF_SERVE_CONF=$tmp/serve.conf
    # shellcheck source=serve_lib.sh
    source "$here/serve_lib.sh"
    serve_load "$rank"
    serve_env
    printf 'ENV %s\n' "${SERVE_ENV[@]}"
    exit 0
  ) 2>&1 ); st=$?
  if [ "$want" = 0 ]; then
    { [ "$st" = 0 ] && grep -q '^ENV TF_DS_AUX=' <<<"$out" &&
      [ "$(grep '^ENV TF_DS_NON_BOS_GUARD' <<<"$out")" = "$has" ]; } || ok=0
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
  check "off by default (rank $rank)" 0 '' $rank
  check "a conf written before the key: off (rank $rank)" 0 '' $rank 'unset NON_BOS_GUARD'
  for v in 0 1; do
    check "NON_BOS_GUARD=$v reaches rank $rank" 0 "ENV TF_DS_NON_BOS_GUARD=$v" $rank NON_BOS_GUARD=$v
  done
  for v in 2 on check; do
    check "NON_BOS_GUARD=$v refused (rank $rank)" 1 \
      "NON_BOS_GUARD must be empty, 0 or 1, not $v" $rank NON_BOS_GUARD=$v
  done
done

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
