#!/usr/bin/env python3
"""Build frozen source on Andromeda while offline; copy immutable artifacts to Vivian."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from dma_research import SOURCE, identity
from research_window import Window, W


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--label', required=True)
    p.add_argument('--wmma-probe', action='store_true')
    p.add_argument('--host-aux-check', action='store_true')
    p.add_argument('--retry-source-seconds', type=int, default=0, help='After a compile failure, briefly allow a new clean source commit inside the same guarded window')
    a = p.parse_args()
    if not 0 <= a.retry_source_seconds <= 120:
        raise ValueError('Keep compile retry waits bounded to two minutes')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', a.label):
        raise ValueError('Literal label required')
    dest = W/'deploy'/a.label
    if dest.exists():
        raise FileExistsError('Do not overwrite immutable artifacts: ' + str(dest))
    commit = identity()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    rid = 'dma-build-' + stamp + '-' + a.label
    with Window(rid) as window:
        if a.wmma_probe:
            micro = W/'micro'/a.label
            micro.mkdir(parents=True)
            probe = micro/'wmma-bank-probe'
            window.run(['/opt/rocm/10.1.0/bin/hipcc', '--offload-arch=gfx1151', '-O3',
                        str(SOURCE/'tools/dsv41-hip/wmma_bank_probe.hip'), '-o', str(probe)],
                       'probe-compile', 60)
            window.run(['/opt/rocm/10.1.0/bin/hipcc', '--offload-arch=gfx1151', '-O3', '--cuda-device-only', '-S',
                        str(SOURCE/'tools/dsv41-hip/wmma_bank_probe.hip'), '-o', str(micro/'probe.s')],
                       'probe-assembly', 30)
            window.run(['flock', '-n', '/var/tmp/halo-gpu.lock', str(probe)], 'probe-andromeda', 30)
            window.run(['ssh', 'node0', 'mkdir', '-p', 'tfp/prefill-optimization/micro/'+a.label], 'probe-remote-dir', 15)
            window.run(['scp', '-q', str(probe), 'node0:tfp/prefill-optimization/micro/'+a.label+'/'], 'probe-copy', 15)
            window.run(['ssh', 'node0', 'flock', '-n', '/var/tmp/halo-gpu.lock',
                        'tfp/prefill-optimization/micro/'+a.label+'/wmma-bank-probe'], 'probe-vivian', 30)
        env = os.environ.copy()
        env.update(TF_RDMA_TEST_DEVICE='rocep195s0', TF_RDMA_GID_INDEX='3')
        command = ['bash', '-c', 'source "$HOME/tfp/env.sh"; exec tools/dsv41-hip/zig_build.sh test test-dsv41-hip-host native-hip dsv41-hip-coll-build -Dhip-arch=gfx1151 -Drocm="$ROCM_PATH" -Dhipcc="$ROCM_PATH/bin/hipcc" -Dhip-include="$ROCM_PATH/include" -Dhip-device-lib="$ROCM_PATH/lib/llvm/amdgcn/bitcode" -Dhip-triton-kit="$HOME/tfp/tri/kit/gfx1151" --summary all']
        while True:
            try:
                window.run(command, 'compile-and-test', 780, cwd=SOURCE, env=env, minimum=300)
                break
            except subprocess.CalledProcessError:
                if not a.retry_source_seconds or window.remaining() < 360:
                    raise
                print(json.dumps(dict(compile_failed=commit, waiting_for_clean_fix_seconds=a.retry_source_seconds)), flush=True)
                deadline = time.monotonic()+min(a.retry_source_seconds, window.remaining()-300)
                while time.monotonic() < deadline:
                    try:
                        revised = identity()
                    except RuntimeError:
                        revised = commit
                    if revised != commit:
                        subprocess.run(['git', 'merge-base', '--is-ancestor', commit, revised], cwd=SOURCE, check=True)
                        commit = revised
                        break
                    time.sleep(1)
                else:
                    raise
        if identity() != commit:
            raise RuntimeError('Source changed during compilation')
        dest.mkdir()
        shutil.copytree(SOURCE/'tools', dest/'tools')
        shutil.copytree(SOURCE/'zig-out/native-hip', dest/'native-hip')
        if identity() != commit:
            raise RuntimeError('Source changed during bundle creation')
        record = dict(schema='tf-port-deploy/1', commit=commit, bin_commit=commit, clean=True,
                      tree=subprocess.check_output(['git', 'rev-parse', 'HEAD^{tree}'], cwd=SOURCE, text=True).strip(),
                      purpose='isolated DMA-on critical-path candidate ' + a.label)
        (dest/'DEPLOY.json').write_text(json.dumps(record, indent=2))
        files = {str(path.relative_to(dest)): hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in (dest/'native-hip').rglob('*') if path.is_file()}
        (dest/'NATIVE-SHA256.json').write_text(json.dumps(files, indent=2))
        window.run(['scp', '-qr', str(dest), 'node0:tfp/prefill-optimization/deploy/'], 'bundle-copy', 75, minimum=90)
        check = ('import hashlib,json;from pathlib import Path;p=Path.home()/"tfp/prefill-optimization/deploy"/'
                 + repr(a.label) + ';d=json.loads((p/"NATIVE-SHA256.json").read_text());'
                 'assert all(hashlib.sha256((p/n).read_bytes()).hexdigest()==h for n,h in d.items());'
                 'print("Verified",len(d),"immutable native files")')
        window.run(['ssh', '-o', 'BatchMode=yes', 'node0', 'python3 -c ' + __import__('shlex').quote(check)],
                   'remote-native-verify', 45)
        if a.host_aux_check:
            for fault in ('none', 'site', 'close'):
                window.run([sys.executable, str(SOURCE/'tools/dsv41-hip/host_aux_pair.py'), '--bundle', a.label,
                            '--fault', fault, '--prefix', str(W/'results'/(rid+'-aux-'+fault))],
                           'aux-'+fault, 50, minimum=65)
    print(json.dumps(dict(bundle=a.label, commit=commit, restored=True)), flush=True)


if __name__ == '__main__':
    main()
