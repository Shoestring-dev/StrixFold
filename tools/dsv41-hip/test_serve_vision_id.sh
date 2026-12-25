#!/bin/bash
# test_serve_vision_id.sh: serve_lib.sh's VISION_SUMS_SHA256 (#88): MODALITIES=text_image without it is refused on both
# ranks, and with it both ranks export the same TF_DS_VISION_ID ("<bias 16 hex>-<sidecar SHA256SUMS 16 hex>"); a text
# setup needs no value and exports no id. Host only, as test_serve_hc_inline.sh: serve.conf with its paths pointed at a
# scratch deploy, resolved by serve_load + serve_env in a subshell per case. Rank 0's comparison of the value with its sidecar's
# SHA256SUMS stays in serve_check (it reads files) and is not exercised here.
# Run: tools/dsv41-hip/test_serve_vision_id.sh (exit 0 when every case passes).
set -u
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/deploy/ds-kit/vision" "$tmp/vision" "$tmp/in"
echo '{"commit": "70cfb8c"}' >"$tmp/deploy/DEPLOY.json"
for f in rope-plain-cos rope-plain-sin rope-compressed-cos rope-compressed-sin; do
  truncate -s $((16384 * 128)) "$tmp/deploy/ds-kit/$f.f32"
done
printf 'bias' >"$tmp/deploy/ds-kit/vision/gate_bias_vl.safetensors"
bias=$(sha256sum "$tmp/deploy/ds-kit/vision/gate_bias_vl.safetensors" | cut -d' ' -f1)
printf 'tower' >"$tmp/vision/tower.safetensors"
(cd "$tmp/vision" && sha256sum tower.safetensors >SHA256SUMS)
sums=$(sha256sum "$tmp/vision/SHA256SUMS" | cut -d' ' -f1)
want_id="${bias:0:16}-${sums:0:16}"
pass=0 fail=0

# resolve RANK KEY=VALUE...: serve_load + serve_env; prints SERVE_ENV one word a line, or the die
resolve() {
  local rank=$1; shift
  { cat "$here/serve.conf"; printf "DEPLOY_DIR='%s'\n" "$tmp/deploy"; printf '%s\n' "$@"; } >"$tmp/serve.conf"
  (
    export TF_SERVE_CONF=$tmp/serve.conf
    # shellcheck source=serve_lib.sh
    source "$here/serve_lib.sh"
    serve_load "$rank"
    serve_env
    printf 'ENV %s\n' "${SERVE_ENV[@]}"
    exit 0
  ) 2>&1
}

# check NAME WANT_STATUS PATTERN_PRESENT PATTERN_ABSENT RANK KEY=VALUE...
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

img=(MODALITIES=text_image "VISION_DIR='$tmp/vision'" "VISION_BIAS_SHA256=$bias")
check "text: no VISION_SUMS_SHA256 needed, no id (rank 0)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_VISION_ID=.*' 0 MODALITIES=text
check "text: no VISION_SUMS_SHA256 needed, no id (rank 1)" 0 'ENV TF_DS_AUX=hip' 'ENV TF_DS_VISION_ID=.*' 1 MODALITIES=text
check "text_image without VISION_SUMS_SHA256 refused (rank 0)" 1 '.*needs VISION_SUMS_SHA256.*sha256sum .*/SHA256SUMS.*' 'ENV .*' 0 "${img[@]}"
check "text_image without VISION_SUMS_SHA256 refused (rank 1)" 1 '.*needs VISION_SUMS_SHA256.*sha256sum .*/SHA256SUMS.*' 'ENV .*' 1 "${img[@]}"
check "text_image with a VISION_SUMS_SHA256 that is no sha256 refused" 1 '.*needs VISION_SUMS_SHA256.*' 'ENV .*' 0 "${img[@]}" VISION_SUMS_SHA256=abc
check "text_image with it: the id reaches rank 0" 0 "ENV TF_DS_VISION_ID=$want_id" '' 0 "${img[@]}" "VISION_SUMS_SHA256=$sums"
check "text_image with it: the same id reaches rank 1" 0 "ENV TF_DS_VISION_ID=$want_id" '' 1 "${img[@]}" "VISION_SUMS_SHA256=$sums"

echo "$pass passed, $fail failed"
[ "$fail" = 0 ]
