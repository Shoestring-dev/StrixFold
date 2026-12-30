#!/bin/bash
# test_serve_agents_conf.sh: serve.agents.conf added to the end of serve.conf, as docs/GETTING-STARTED.md says: both
# ranks resolve it on the 65,536-row RoPE tables that guide prepares, its values reach them, it names only keys that
# serve.conf explains, each once, and the start's probe has room for a thinking reply. Host only: serve.conf with its
# paths pointed at a scratch deploy (DEPLOY.json and sparse RoPE tables), one subshell per case.
# Run: tools/dsv41-hip/test_serve_agents_conf.sh (exit 0 when every case passes).
set -u
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/deploy/ds-kit"
echo '{"commit": "70cfb8c"}' >"$tmp/deploy/DEPLOY.json"
pass=0 fail=0
ok() { pass=$((pass + 1)); echo "PASS $1"; }
bad() { fail=$((fail + 1)); echo "FAIL $1"; sed 's/^/    /' <<<"${2:-}" | tail -n 20; }

# resolve RANK ROWS: serve.conf + serve.agents.conf on tables of ROWS rows: SERVE_ENV, SERVE_CMD (an option and its
# value on one line) and the values the scripts use, or the die
resolve() {
  local f
  for f in rope-plain-cos rope-plain-sin rope-compressed-cos rope-compressed-sin; do
    truncate -s $(($2 * 128)) "$tmp/deploy/ds-kit/$f.f32"
  done
  { cat "$here/serve.conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"
    cat "$here/serve.agents.conf"; } >"$tmp/serve.conf"
  (
    export TF_SERVE_CONF=$tmp/serve.conf
    # shellcheck source=serve_lib.sh
    source "$here/serve_lib.sh"
    serve_load "$1"
    serve_env
    serve_cmd
    printf 'ENV %s\n' "${SERVE_ENV[@]}"
    echo "CMD ${SERVE_CMD[*]}" | sed 's/ --/\nCMD --/g'
    printf 'SET %s\n' "STREAMS=$STREAMS" "CONTEXT=$CONTEXT" "POOL=$POOL" "PROBE_MAX_TOKENS=$PROBE_MAX_TOKENS"
    exit 0
  ) 2>&1
}

# has NAME OUTPUT LINE...: every LINE is a whole line of OUTPUT
has() {
  local name=$1 out=$2 l; shift 2
  for l in "$@"; do
    grep -qxF -- "$l" <<<"$out" || { bad "$name: no line '$l'" "$out"; return; }
  done
  ok "$name"
}

out=$(resolve 0 65536); st=$?
[ "$st" = 0 ] && ok "rank 0 resolves on the 65,536-row tables" ||
  bad "rank 0 on the 65,536-row tables (status $st)" "$out"
has "the sampling, thinking and reply length reach the server" "$out" 'CMD --temperature 1.0' 'CMD --thinking' \
  'CMD --max-tokens 262144' 'ENV TF_TOP_K_MAX=56' 'ENV TF_SEED_RANDOM=1'
has "the chats and their room reach rank 0" "$out" 'CMD --parallel 4' 'CMD --context 65487' 'ENV TF_DS_STREAMS=4' \
  'ENV TF_DS_POOL=261948' 'CMD --prompt-cache-gib 2'
has "the reading order and the keepalive reach rank 0" "$out" 'ENV TF_FILL_CUT_IN=4096' 'ENV TF_FILL_ROUNDS_AUTO=1' \
  'ENV TENSORFOLD_SSE_KEEPALIVE=15'
has "the drafts' temperature reaches rank 0" "$out" 'CMD --draft-temperature 0.9'
get() { sed -n "s/^SET $1=//p" <<<"$out"; }
[ "$(get POOL)" = $(($(get STREAMS) * $(get CONTEXT))) ] && ok "the pool holds every chat at its full context" ||
  bad "the pool holds every chat at its full context" "$(grep '^SET' <<<"$out")"
[ "$(get PROBE_MAX_TOKENS)" -ge 1024 ] && ok "the probe has room for a thinking reply" ||
  bad "the probe has room for a thinking reply" "$(grep '^SET' <<<"$out")"

out=$(resolve 1 65536); st=$?
[ "$st" = 0 ] && ok "rank 1 resolves on the same tables" || bad "rank 1 on the same tables (status $st)" "$out"
has "rank 1 gets the same room" "$out" 'CMD --streams 4' 'CMD --context 65487' 'CMD --pool 261948'

out=$(resolve 0 16384); st=$?
[ "$st" != 0 ] && grep -q "past the RoPE tables' 16384 rows" <<<"$out" && ok "shorter tables are refused by name" ||
  bad "shorter tables are refused by name (status $st)" "$out"

keys=$(sed -nE 's/^([A-Z][A-Z0-9_]*)=.*/\1/p' "$here/serve.agents.conf")
for k in $keys; do grep -qE "^#?$k=" "$here/serve.conf" || bad "$k is not a key of serve.conf"; done
twice=$(sort <<<"$keys" | uniq -d)
[ -z "$twice" ] && ok "each key once, $(wc -l <<<"$keys") in all" || bad "a key twice" "$twice"

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
