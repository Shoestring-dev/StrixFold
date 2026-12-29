#!/bin/bash
# serve_lib.sh's COLL_FOLD_LATE key: a row count reaches both ranks, 0 exports nothing (host only; exit 0 = all pass)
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

# check NAME STATUS WANT RANK KEY=VALUE...: WANT = SERVE_ENV's TF_COLL_FOLD_LATE (status 0), or the refusal's text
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
      [ "$(sed -n 's/^ENV \(TF_COLL_FOLD_LATE\)/\1/p' <<<"$out" | paste -sd' ')" = "$has" ]; } || ok=0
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
  on="HC_SIDE=0 HC_INLINE=1 COLL_KIND=proxy"
  # shellcheck disable=SC2086
  {
    check "off by default (rank $rank)" 0 '' $rank
    check "a conf written before the key: off (rank $rank)" 0 '' $rank 'unset COLL_FOLD_LATE'
    check "empty is off (rank $rank)" 0 '' $rank $on COLL_FOLD_LATE=
    check "0 needs nothing else (rank $rank)" 0 '' $rank HC_INLINE=0 COLL_FOLD_HCPRE2=0 COLL_FOLD_LATE=0
    for v in 1 3 64; do
      check "COLL_FOLD_LATE=$v (rank $rank)" 0 "TF_COLL_FOLD_LATE=$v" $rank $on COLL_FOLD_LATE=$v
    done
    check "beside COLL_FOLD_HCPRE2=1 (rank $rank)" 0 "TF_COLL_FOLD_LATE=3" $rank $on COLL_FOLD_HCPRE2=1 COLL_FOLD_LATE=3
    check "without the fold refused (rank $rank)" 1 "COLL_FOLD_LATE=3 needs COLL_FOLD_HCPRE2 empty or 1" $rank $on COLL_FOLD_HCPRE2=0 COLL_FOLD_LATE=3
    check "without the inline mixes refused (rank $rank)" 1 "COLL_FOLD_LATE=3 needs HC_INLINE=1" $rank HC_INLINE=0 COLL_FOLD_LATE=3
    check "over tcp_host refused (rank $rank)" 1 "COLL_FOLD_LATE=3 needs COLL_KIND=proxy" $rank HC_SIDE=0 HC_INLINE=1 COLL_KIND=host GRAPHS=0 COLL_PIECE_KIB=0 COLL_FOLD_LATE=3
    for v in 1 sync; do
      check "beside COLL_TIME=$v refused (rank $rank)" 1 "COLL_FOLD_LATE=3 needs COLL_TIME empty or 0" $rank $on GRAPHS=0 COLL_TIME=$v COLL_FOLD_LATE=3
      check "off beside COLL_TIME=$v (rank $rank)" 0 '' $rank $on GRAPHS=0 COLL_TIME=$v COLL_FOLD_LATE=0
    done
    check "beside COLL_TIME=0 (rank $rank)" 0 "TF_COLL_FOLD_LATE=3" $rank $on COLL_TIME=0 COLL_FOLD_LATE=3
    for v in 65 100 03 00 on -1; do
      check "COLL_FOLD_LATE=$v refused (rank $rank)" 1 "COLL_FOLD_LATE must be 0 or a row count from 1 to 64, not $v" $rank $on COLL_FOLD_LATE=$v
    done
  }
done

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
