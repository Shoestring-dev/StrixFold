#!/usr/bin/env python3
"""Offline assembly roundtrip, real-kernel exactness and timing; restore current DMA-on service."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import yaml

SOURCE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(SOURCE/'tools/dsv41-hip'))
from dma_research import identity
from research_window import Window,W
from bank_layout_patch import elf_sections, generate, NAME


def metadata(path):
    text=subprocess.check_output(['/opt/rocm/10.1.0/llvm/bin/llvm-readelf','--notes',str(path)],text=True,timeout=10)
    return yaml.safe_load(text[text.index('---'):])


def main():
    p=argparse.ArgumentParser();p.add_argument('--label',default='wmma-real-kernel-v1');a=p.parse_args()
    if not a.label.replace('-','').isalnum():raise ValueError('Literal label required')
    commit=identity();dest=W/'research'/a.label;dest.mkdir()
    original=W/'deploy/rdma-overlap-cadence/native-hip/share/tensorfold/hip/gfx1151/dsv41'
    manifest=json.loads((original/'manifest.json').read_text())
    source_object=next(o for o in manifest['objects']if o['origin']=='exl3_pf.hip')
    reference=original/source_object['file']
    assert hashlib.sha256(reference.read_bytes()).hexdigest()==source_object['sha256']
    baseline=dest/'baseline.s';shutil.copyfile(W/'research/wmma-layout-v1/baseline.s',baseline)
    candidate,proof=generate(baseline.read_text());(dest/'candidate.s').write_text(candidate)
    probe_source=SOURCE/'tools/dsv41-hip/wmma_layout_kernel_probe.cpp'
    rid='dma-bank-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    with Window(rid)as window:
        window.sample(rid)
        for mode in ('baseline','candidate'):
            window.run(['/opt/rocm/10.1.0/llvm/bin/clang','-target','amdgcn-amd-amdhsa','-mcpu=gfx1151',
                '-x','assembler','-c',str(dest/(mode+'.s')),'-o',str(dest/(mode+'.o'))],mode+'-assemble',45)
            window.run(['/opt/rocm/10.1.0/llvm/bin/ld.lld','-shared',str(dest/(mode+'.o')),'-o',str(dest/(mode+'.hsaco'))],mode+'-link',20)
        if elf_sections(dest/'baseline.hsaco')['.text']!=elf_sections(reference)['.text']:
            raise RuntimeError('Baseline assembly roundtrip changed executable bytes; refuse GPU experiment')
        for name in ('baseline','candidate'):
            h=struct.unpack_from('<16sHHIQQQIHHHHHH',(dest/(name+'.hsaco')).read_bytes())
            if h[1]!=3 or h[2]!=224 or h[7]!=source_object['e_flags']:raise RuntimeError('ELF ABI mismatch')
        old,new=metadata(reference),metadata(dest/'candidate.hsaco')
        kernels={k['.name']:k for k in new['amdhsa.kernels']}
        for kernel in old['amdhsa.kernels']:
            expected=dict(kernel)
            if expected['.name']==NAME:expected['.vgpr_count']=256
            if kernels.pop(expected['.name'])!=expected:raise RuntimeError('Unexpected kernel metadata change')
        if kernels:raise RuntimeError('Unexpected new kernel')
        proof.update(original_object_sha256=source_object['sha256'],baseline_roundtrip_text_exact=True,
            controller_commit=commit,probe_source_sha256=hashlib.sha256(probe_source.read_bytes()).hexdigest(),
            baseline_sha256=hashlib.sha256((dest/'baseline.hsaco').read_bytes()).hexdigest(),
            candidate_sha256=hashlib.sha256((dest/'candidate.hsaco').read_bytes()).hexdigest(),metadata_verified=True)
        (dest/'proof.json').write_text(json.dumps(proof,indent=2))
        window.run(['/opt/rocm/10.1.0/bin/hipcc','--offload-arch=gfx1151','-O2','-std=c++20',
            '-I'+str(SOURCE/'zig/kernels/hip/dsv41'),str(probe_source),'-o',str(dest/'probe')],'compile-probe',60)
        remote='tfp/prefill-optimization/micro/'+rid
        window.run(['ssh','node0','mkdir','-p',remote],'remote-dir',15)
        window.run(['scp','-q',str(dest/'probe'),str(dest/'baseline.hsaco'),str(dest/'candidate.hsaco'),'node0:'+remote+'/'],'copy',30)
        for host in ('andromeda','vivian'):
            command=['flock','-w','10','/var/tmp/halo-gpu.lock',str(dest/'probe'),str(dest/'baseline.hsaco'),str(dest/'candidate.hsaco')]
            if host=='vivian':command=['ssh','node0','bash','-c',__import__('shlex').quote('source "$HOME/tfp/env.sh"; exec flock -w 10 /var/tmp/halo-gpu.lock "$HOME/'+remote+'/probe" "$HOME/'+remote+'/baseline.hsaco" "$HOME/'+remote+'/candidate.hsaco"')]
            else:
                command=['bash','-c','source "$HOME/tfp/env.sh"; exec "$@"','bank-probe',*command]
            window.run(command,'probe-'+host,75,minimum=100)
            raw=window.path.with_name(window.path.stem+'-probe-'+host+'.log')
            rows=[json.loads(line)for line in raw.read_text().splitlines()if line.startswith('{')]
            correctness=[r for r in rows if r.get('kind')=='correctness']
            if len(correctness)!=10 or not all(r['exact'] and r['guards'] for r in correctness):raise RuntimeError('Incomplete GPU correctness')
            (W/'results'/(rid+'-'+host+'.json')).write_text(json.dumps(dict(run=rid,host=host,proof=str(dest/'proof.json'),records=rows),indent=2))
    print(json.dumps(dict(run=rid,restored=True,results=str(W/'results'/(rid+'-*.json')))),flush=True)


if __name__=='__main__':main()
