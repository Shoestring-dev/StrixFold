#!/bin/bash
# test_serve_coll_fold_hcpre2.sh: serve_lib.sh's COLL_FOLD_HCPRE2 key (empty/0/1; exported to both ranks when set).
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

resolve() {
  local rank=$1; shift
  { cat "$here/serve.conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"; printf '%s\n' "$@"; } >"$tmp/serve.conf"
  (
    export TF_SERVE_CONF=$tmp/serve.conf
    source "$here/serve_lib.sh"
    serve_load "$rank"
    serve_env
    printf 'ENV %s\n' "${SERVE_ENV[@]}"
    exit 0
  ) 2>&1
}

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

check "default empty exports nothing (rank 0)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_COLL_FOLD_HCPRE2.*' 0
check "default empty exports nothing (rank 1)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_COLL_FOLD_HCPRE2.*' 1
check "COLL_FOLD_HCPRE2=0 reaches rank 0" 0 'ENV TF_DS_COLL_FOLD_HCPRE2=0' '' 0 COLL_FOLD_HCPRE2=0
check "COLL_FOLD_HCPRE2=0 reaches rank 1" 0 'ENV TF_DS_COLL_FOLD_HCPRE2=0' '' 1 COLL_FOLD_HCPRE2=0
check "COLL_FOLD_HCPRE2=1 reaches rank 0" 0 'ENV TF_DS_COLL_FOLD_HCPRE2=1' '' 0 COLL_FOLD_HCPRE2=1
check "COLL_FOLD_HCPRE2=1 reaches rank 1" 0 'ENV TF_DS_COLL_FOLD_HCPRE2=1' '' 1 COLL_FOLD_HCPRE2=1
check "invalid value refused" 1 '' '' 0 COLL_FOLD_HCPRE2=yes

echo "summary: $pass passed, $fail failed"
[ "$fail" = 0 ]
