#!/bin/bash
# test_serve_reply_states.sh: serve_lib.sh's REPLY_STATES key (empty, 0 or 1; 1 refused without PROMPT_CACHE_GIB > 0;
# TF_DS_REPLY_STATES=1 to both ranks when on, nothing when off). Host only: serve.conf with its paths pointed at a
# scratch deploy (DEPLOY.json and sparse RoPE tables), resolved by serve_load + serve_env (+ serve_cmd's rank 1 argv)
# in a subshell per case.
# Run: tools/dsv41-hip/test_serve_reply_states.sh (exit 0 when every case passes).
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

none='ENV TF_DS_REPLY_STATES.*'
check "off by default: no TF_DS_REPLY_STATES (rank 0)" 0 'ENV TF_DS_AUX=hip' "$none" 0
check "off by default: no TF_DS_REPLY_STATES (rank 1)" 0 'ENV TF_DS_AUX=hip' "$none" 1
check "a conf written before the key: off" 0 'ENV TF_DS_AUX=hip' "$none" 0 'unset REPLY_STATES'
check "empty exports nothing, with the prompt cache on" 0 'ENV TF_DS_AUX=hip' "$none" 0 REPLY_STATES= PROMPT_CACHE_GIB=2
check "REPLY_STATES=0 exports nothing (rank 0)" 0 'ENV TF_DS_AUX=hip' "$none" 0 REPLY_STATES=0 PROMPT_CACHE_GIB=2
check "REPLY_STATES=0 exports nothing (rank 1)" 0 'ENV TF_DS_AUX=hip' "$none" 1 REPLY_STATES=0 PROMPT_CACHE_GIB=2
check "REPLY_STATES=1 reaches rank 0" 0 'ENV TF_DS_REPLY_STATES=1' '' 0 REPLY_STATES=1 PROMPT_CACHE_GIB=2
check "REPLY_STATES=1 reaches rank 1 (environment)" 0 'ENV TF_DS_REPLY_STATES=1' '' 1 REPLY_STATES=1 PROMPT_CACHE_GIB=2
check "REPLY_STATES=1 adds no rank 1 argument" 0 'CMD --side' 'CMD --reply.*' 1 REPLY_STATES=1 PROMPT_CACHE_GIB=2
check "a fraction of a GiB is enough" 0 'ENV TF_DS_REPLY_STATES=1' '' 0 REPLY_STATES=1 PROMPT_CACHE_GIB=0.5
check "REPLY_STATES=2 refused" 1 '.*REPLY_STATES must be 0 or 1, not 2' 'ENV .*' 0 REPLY_STATES=2 PROMPT_CACHE_GIB=2
check "REPLY_STATES=yes refused (rank 1)" 1 '.*REPLY_STATES must be 0 or 1, not yes' 'ENV .*' 1 REPLY_STATES=yes PROMPT_CACHE_GIB=2
check "REPLY_STATES=1 without a prompt cache refused (rank 0)" 1 '.*REPLY_STATES=1 needs PROMPT_CACHE_GIB > 0.*' 'ENV .*' 0 REPLY_STATES=1
check "REPLY_STATES=1 without a prompt cache refused (rank 1)" 1 '.*REPLY_STATES=1 needs PROMPT_CACHE_GIB > 0.*' 'ENV .*' 1 REPLY_STATES=1 PROMPT_CACHE_GIB=0.0

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
