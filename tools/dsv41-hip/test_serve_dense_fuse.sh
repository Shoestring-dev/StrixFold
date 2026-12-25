#!/bin/bash
# serve_lib.sh's DENSE_FUSE key: 1 or check reaches both ranks, 0 exports nothing (host only; exit 0 = all pass)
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

# check NAME STATUS WANT RANK KEY=VALUE...: WANT = SERVE_ENV's TF_DS_DENSE_FUSE (status 0), or the refusal's text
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
      [ "$(sed -n 's/^ENV \(TF_DS_DENSE_FUSE\)/\1/p' <<<"$out" | paste -sd' ')" = "$has" ]; } || ok=0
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
  check "a conf written before the key: off (rank $rank)" 0 '' $rank 'unset DENSE_FUSE'
  check "empty is off (rank $rank)" 0 '' $rank DENSE_FUSE=
  for v in 1 check; do
    check "DENSE_FUSE=$v (rank $rank)" 0 "TF_DS_DENSE_FUSE=$v" $rank DENSE_FUSE=$v
  done
  for v in 2 on Check; do
    check "DENSE_FUSE=$v refused (rank $rank)" 1 "DENSE_FUSE must be 0, 1, or check, not $v" $rank DENSE_FUSE=$v
  done
done

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
