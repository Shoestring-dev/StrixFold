#!/bin/bash
# build.sh hip OUT   card.hip, stand.hip and card_test, card_fill.hip, fill_stand.hip and fill_test for gfx1151, in the builder container
# build.sh cpu OUT   fill_test with card_fill.hip as host code (cpu_shim/): OUT/fill_test OUT --quick checks the logic and the test
# build.sh cuda OUT  card.hip, stand.hip and card_test on this machine's NVIDIA card, through cuda_shim/ (logic and data, not gfx1151)
# Run: OUT/card_test OUT; then OUT/card_test OUT --spoil, which must FAIL; the same with fill_test. Under a minute. Nothing else may use the iGPU.
# On the node with the iGPU, in the runtime container:
#   podman run --rm --pull=never --network none --userns=keep-id --group-add keep-groups --device /dev/kfd --device /dev/dri \
#     --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1:-1 -v OUT:/t:ro localhost/strixfold-runtime:rocm10.0 /t/card_test /t
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../../.." && pwd); mode=$1; out=$(realpath -m "$2"); mkdir -p "$out"
box() { exec podman run --rm --pull=never --network none --cpus 4 --memory 5g -v "$root":/s:ro -v "$out":/o localhost/strixfold-builder:rocm10.0 bash /s/tools/dsv41-hip/card/build.sh "$1" /o; }
case $mode in
hip) box inside ;;
cpu) box inside-cpu ;;
inside)
    flags=(--offload-arch=gfx1151 --offload-device-only --no-gpu-bundle-output -O3 -std=c++20 -fno-gpu-rdc -mno-wavefrontsize64 -ffp-contract=off -fno-fast-math
        -fdenormal-fp-math=ieee -D__HIP_PLATFORM_AMD__ --rocm-path=/opt/rocm --rocm-device-lib-path=/opt/rocm/lib/llvm/amdgcn/bitcode -Wall -Wextra -Wno-unused-command-line-argument)
    /opt/rocm/bin/hipcc "${flags[@]}" "$root/zig/kernels/hip/dsv41/card.hip" -o "$out/card.hsaco"
    /opt/rocm/bin/hipcc "${flags[@]}" "$here/stand.hip" -o "$out/stand.hsaco"
    g++ -std=c++20 -O2 -ffp-contract=off -Wall -D__HIP_PLATFORM_AMD__ -isystem /opt/rocm/include "$here/card_test.cpp" -L/opt/rocm/lib -lamdhip64 -lpthread -o "$out/card_test"
    /opt/rocm/bin/hipcc "${flags[@]}" "$root/zig/kernels/hip/dsv41/card_fill.hip" -o "$out/card_fill.hsaco"
    /opt/rocm/bin/hipcc "${flags[@]}" "$here/fill_stand.hip" -o "$out/fill_stand.hsaco"
    g++ -std=c++20 -O3 -march=x86-64-v3 -Wall -D__HIP_PLATFORM_AMD__ -isystem /opt/rocm/include "$here/fill_test.cpp" -L/opt/rocm/lib -lamdhip64 -lpthread -o "$out/fill_test" ;;
inside-cpu)
    g++ -std=c++20 -O3 -march=x86-64-v3 -Wall -Wno-unknown-pragmas -U_FORTIFY_SOURCE -I"$here/cpu_shim" "$here/cpu_shim/kernels.cpp" "$here/fill_test.cpp" -lpthread -o "$out/fill_test" ;;
cuda)
    cuda=${CUDA:-/usr/local/cuda}
    for f in "$root/zig/kernels/hip/dsv41/card.hip" "$here/stand.hip"; do
        "$cuda/bin/nvcc" -x cu -O3 -std=c++20 -fmad=false --fatbin -arch=sm_86 -I"$here/cuda_shim" "$f" -o "$out/$(basename "$f" .hip).hsaco"
    done
    g++ -std=c++20 -O2 -ffp-contract=off -Wall -I"$here/cuda_shim" -I"$cuda/include" "$here/card_test.cpp" -L"$cuda/lib64" -lcuda -lpthread -o "$out/card_test" ;;
*) echo "build.sh hip|cpu|cuda OUT" >&2; exit 2 ;;
esac
