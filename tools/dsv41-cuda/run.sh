#!/bin/bash
# run.sh cpu|nomodel|all: the card kernels' tests that need no card, those that need a card but no weights too, or all of them
# (all: TF_CARD_WEIGHTS, extract.py's output). PYTHON: one with numpy and ml_dtypes. TF_CARD_SM: the architectures whose code to run, one full
# pass each ("86,89"); by default the newest the card runs. One line a test; the logs are in $TF_CARD_OUT/log (.../log/sm_NN for a card's tests).
here=$(cd "$(dirname "$0")" && pwd); kernels=$here/../../zig/kernels/cuda/dsv41_card; py="${PYTHON:-python3} -B"; what=${1:?cpu, nomodel or all}
case $what in cpu|nomodel|all) ;; *) echo "run.sh cpu|nomodel|all, not $what"; exit 2 ;; esac
export TF_CARD_OUT=${TF_CARD_OUT:-${TMPDIR:-/tmp}/dsv41-card-$UID}; log=$TF_CARD_OUT/log; mkdir -p "$log"; bad=0
one() { # name, command: its output to the log
    local n=$1 t=$SECONDS; shift
    if "$@" > "$log/$n" 2>&1; then echo "ok     $n ($((SECONDS - t)) s): $(tail -n 1 "$log/$n")"; else bad=$((bad + 1)); echo "FAILED $n: see $log/$n"; fi
}
locked() { if [ -n "$TF_CARD_LOCK" ]; then flock "$TF_CARD_LOCK" "$@"; else "$@"; fi; } # for the tests that fault on purpose
one headers bash -e -c 'for h in attn dense index_abi link mix_abi route fill fill_link; do cc -std=c99 -Wall -Werror -fsyntax-only -xc "$0/$h.h"; done; echo "8 headers are C99"' "$kernels"
for t in dense/plan_test guards_test; do
    n=${t##*/}; one "${n%_test}" bash -e -c 'cc -std=c99 -Wall -Werror -I"$0" "$1" -o "$2"; "$2"' "$kernels" "$here/$t.c" "$TF_CARD_OUT/$n"
done
one extract $py "$here/extract_test.py"
[ "$what" = cpu ] && { echo "CPU only, no kernel ran: $bad failed"; exit $((bad > 0)); }
sms=$($py "$here/cuda.py") || exit 1 # this card's own, or TF_CARD_SM if it runs all of them
said=
for sm in $sms; do
    export TF_CARD_SM=$sm; before=$bad; log=$TF_CARD_OUT/log/sm_$sm; mkdir -p "$log"; echo "-- the sm_$sm code"
    one link $py "$here/link/link_test.py"
    one head locked $py "$here/route/t_head.py"
    for t in scores rows select far tiny iota; do one "index-$t" $py "$here/index/t_index.py" $t; done
    one index-broken $py "$here/index/broken.py"
    one attn $py "$here/attn/test.py"
    if [ "$what" = all ]; then
        one index-wts $py "$here/index/t_index.py" wts
        one dense bash "$here/dense/run.sh" test
        one dense-broken locked bash "$here/dense/run.sh" broken
        one mix locked $py "$here/mix/t_mix.py"
        one route $py "$here/route/t_route.py"
        one shared $py "$here/route/t_shared.py"
        one prompt $py "$here/fill/fill.py" check --quiet
        one prompt-exact $py "$here/fill/fixtures.py" exact
        one prompt-broken $py "$here/fill/fixtures.py" broken
    fi
    said="$said sm_$sm: $((bad - before)) failed."
done
echo "CPU and card tests: $bad failed.$said"; exit $((bad > 0))
