#!/bin/bash
# run.sh [test|broken]: builds dense.cu into $TF_CARD_OUT and runs its tests on $TF_CARD_WEIGHTS, or the builds broken on purpose (PYTHON: one with numpy)
set -e
here=$(cd "$(dirname "$0")" && pwd); src=$here/../../../zig/kernels/cuda/dsv41_card; out=${TF_CARD_OUT:-${TMPDIR:-/tmp}/dsv41-card-$UID}; what=${1:-test}; py=${PYTHON:-python3}
sm=${TF_CARD_SM:-$("$py" "$here/../cuda.py")}
flags="-std=c++20 -O3 --fmad=false --ftz=false"; for a in ${sm//,/ }; do flags="$flags -gencode arch=compute_$a,code=sm_$a"; done
mkdir -p "$out"
case $what in
test) cc -std=c99 -Wall -Werror -I"$src" "$here/plan_test.c" -o "$out/plan_test"; "$out/plan_test"
    nvcc $flags "$here/litmus.cu" -o "$out/litmus"; "$out/litmus"
    nvcc $flags -fatbin "$src/dense.cu" -o "$out/dense.fatbin"; p=()
    for i in 0 1 2; do "$py" "$here/test_dense.py" "$out/dense.fatbin" decode full part=$i/3 & p+=($!); done
    "$py" "$here/test_dense.py" "$out/dense.fatbin" folds pair & p+=($!)
    for i in "${p[@]}"; do wait "$i"; done ;;
broken) # each deliberately wrong build must run to the end and fail the checks meant for it, and only those
    broken() {
        local b=$1 expect=$2; shift 2
        nvcc $flags -DTF_DS_CARD_DENSE_BREAK=$b -fatbin "$src/dense.cu" -o "$out/broken$b.fatbin"
        echo "broken build $b:"; "$py" "$here/test_dense.py" "$out/broken$b.fatbin" "$@" "expect=$expect" | tail -n 3
        [ "${PIPESTATUS[0]}" = 0 ] || { echo "broken build $b was not caught by $expect"; exit 1; }
    }
    broken 1 'wq_a decode$;wq_a nrmse$' decode full quick
    broken 2 'wq_a decode$;wq_a row invariance$' decode full quick
    # (a reader that does not wait also clears ctl before the writers have counted)
    broken 3 'pair = two launches, layer 12;pair = two launches, layer 0;pair leaves ctl zero' pair
    broken 4 'wq_a row invariance$' decode full quick
    broken 5 'pair = two launches, layer 0' pair
    broken 6 'rope heads of 64' folds
    echo "the six broken builds are caught" ;;
esac
