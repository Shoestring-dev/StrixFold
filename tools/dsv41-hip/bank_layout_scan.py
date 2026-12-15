#!/usr/bin/env python3
"""Offline compiler/register-layout research; never edits a deployed object or launches a GPU kernel."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


def registers(line):
    return [(int(a), int(b)) if a else (int(c), int(c))
            for a, b, c in re.findall(r'\bv\[(\d+):(\d+)\]|\bv(\d+)\b', line.split(';', 1)[0])]


def analyze(body):
    lines = body.splitlines()
    ranges = [r for line in lines for r in registers(line)]
    wmma = [registers(line)[:3] for line in lines if 'v_wmma_f32_16x16x16_f16' in line]
    baseline = [len({r[0] % 4 for r in operands}) == 3 for operands in wmma]
    count = max(b for a, b in ranges)+1
    cuts = []
    if count < 256:
        for cut in range(8, count):
            if any(a < cut <= b for a, b in ranges):
                continue  # a gap here would break a contiguous machine operand
            after = [len({(r[0]+int(r[0]>=cut)) % 4 for r in operands}) == 3 for operands in wmma]
            duals = [line for line in lines if 'v_dual_' in line and any(a>=cut for a,b in registers(line))]
            cuts.append(dict(cut=cut, new_vgprs=count+1, distinct_wmma=sum(after),
                             loses_previously_distinct=sum(x and not y for x,y in zip(baseline,after)),
                             vopd_packets_needing_review=len(duals)))
    return dict(vgprs_from_operands=count, static_wmma=len(wmma), baseline_distinct=sum(baseline),
                legal_whole_kernel_gaps=sorted(cuts,key=lambda c:(-c['distinct_wmma'],c['vopd_packets_needing_review'])),
                limit='Static count is not execution frequency. Even a legal bijective rename needs descriptor/metadata checks, VOPD validity, exact GPU results, and >=5% isolated real-kernel benefit before integration.')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir()
    source = Path(__file__).resolve().parents[2]
    hip = source/'zig/kernels/hip/dsv41/exl3_pf.hip'
    assembly = a.output/'baseline.s'
    command = ['/opt/rocm/10.1.0/bin/hipcc', '--offload-arch=gfx1151', '--offload-device-only', '--no-gpu-bundle-output',
               '-S', '-O3', '-std=c++20', '-fno-gpu-rdc', '-mno-wavefrontsize64', '-ffp-contract=off',
               '-fno-fast-math', '-fdenormal-fp-math=ieee', '-D__HIP_PLATFORM_AMD__', str(hip), '-o', str(assembly)]
    subprocess.run(command, check=True, timeout=100)
    text = assembly.read_text()
    results = {}
    for name in ('tf_ds_exl3_pf_experts_gu64_k6', 'tf_ds_exl3_pf_experts_down64_k6'):
        start = text.index('\n'+name+':')
        end = text.index('.Lfunc_end', start)
        results[name] = analyze(text[start:end])
    report = dict(command=command, source_sha256=hashlib.sha256(hip.read_bytes()).hexdigest(),
                  assembly_sha256=hashlib.sha256(assembly.read_bytes()).hexdigest(), kernels=results)
    (a.output/'layout.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
