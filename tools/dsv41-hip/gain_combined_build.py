#!/usr/bin/env python3
"""Serial isolated native builds in one bounded offline window; immutable artifacts on both hosts."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time
from dma_research import identity
from research_window import Window,W
import source_snapshot

COMMAND=['bash','-c','source "$HOME/tfp/env.sh"; exec tools/dsv41-hip/zig_build.sh test test-dsv41-hip-host native-hip dsv41-hip-coll-build -Dhip-arch=gfx1151 -Drocm="$ROCM_PATH" -Dhipcc="$ROCM_PATH/bin/hipcc" -Dhip-include="$ROCM_PATH/include" -Dhip-device-lib="$ROCM_PATH/lib/llvm/amdgcn/bitcode" -Dhip-triton-kit="$HOME/tfp/tri/kit/gfx1151" --summary all']


def build(window,source,label):
    dest=W/'deploy'/label
    if dest.exists():raise FileExistsError('Refuse existing immutable bundle: '+label)
    commit=identity(source)
    remote_new='from pathlib import Path;assert not(Path.home()/"tfp/prefill-optimization/deploy"/'+repr(label)+').exists()'
    window.run(['ssh','node0','python3 -c '+shlex.quote(remote_new)],'new-destination-'+label,15)
    env=os.environ.copy();env.update(TF_RDMA_TEST_DEVICE='rocep195s0',TF_RDMA_GID_INDEX='3')
    while True:
        try:
            window.run(COMMAND,'compile-'+label,min(600,window.remaining()-60),cwd=source,env=env,minimum=200)
            break
        except subprocess.CalledProcessError:
            deadline=time.monotonic()+min(120,window.remaining()-240)
            revised=commit
            print(json.dumps(dict(compile_failed=commit,source=str(source),bounded_retry_seconds=120)),flush=True)
            while time.monotonic()<deadline:
                try:revised=identity(source)
                except RuntimeError:pass
                if revised!=commit:
                    subprocess.run(['git','merge-base','--is-ancestor',commit,revised],cwd=source,check=True)
                    commit=revised;break
                time.sleep(1)
            else:raise
    if identity(source)!=commit:raise RuntimeError('Source changed during compile')
    dest.mkdir()
    shutil.copytree(source/'tools',dest/'tools')
    shutil.copytree(source/'zig-out/native-hip',dest/'native-hip')
    if identity(source)!=commit:raise RuntimeError('Source changed during package')
    snapshot=source_snapshot.create(source,commit,dest/"source")
    record=dict(source_archive_sha256=snapshot["archive_sha256"],source_subdirectory="source/TensorFold",schema='tf-port-deploy/1',commit=commit,bin_commit=commit,clean=True,
        tree=subprocess.check_output(['git','rev-parse','HEAD^{tree}'],cwd=source,text=True).strip(),
        purpose='isolated whole-engine DMA-BUF gain candidate '+label)
    (dest/'DEPLOY.json').write_text(json.dumps(record,indent=2))
    files={str(p.relative_to(dest)):hashlib.sha256(p.read_bytes()).hexdigest()for p in(dest/'native-hip').rglob('*')if p.is_file()}
    (dest/'NATIVE-SHA256.json').write_text(json.dumps(files,indent=2))
    window.run(['scp','-qr',str(dest),'node0:tfp/prefill-optimization/deploy/'],'copy-'+label,60,minimum=80)
    check=('import hashlib,json;from pathlib import Path;p=Path.home()/"tfp/prefill-optimization/deploy"/'+repr(label)+
        ';d=json.loads((p/"NATIVE-SHA256.json").read_text());assert all(hashlib.sha256((p/n).read_bytes()).hexdigest()==v for n,v in d.items());print("immutable native hash verification passed")')
    window.run(['ssh','node0','python3 -c '+shlex.quote(check)],'verify-'+label,30)
    window.run(['ssh','node0','python3 -c '+shlex.quote(source_snapshot.remote_verify('tfp/prefill-optimization/deploy/'+label+'/source',commit,snapshot['archive_sha256']))],
        'source-verify-'+label,30)
    return dict(bundle=label,commit=commit,native_files=len(files),source_files=len(snapshot["files"]),source_archive_sha256=snapshot["archive_sha256"],both_hosts_source_verified=True)


def main():
    rid='dma-combined-build-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    sources=[(W/'worktrees/dmabuf-engram-steal','dma-engram-steal-v1'),
             (W/'worktrees/dmabuf-producer-tiles','dma-producer-tiles-v2')]
    for source,label in sources:
        identity(source)
        if(W/'deploy'/label).exists():raise FileExistsError(label)
    outputs=[]
    with Window(rid)as window:
        for source,label in sources:outputs.append(build(window,source,label))
        baseline_source=source_snapshot.mirror_baseline(window,sources[0][0])
        report=dict(run=rid,artifacts=outputs,baseline_source=baseline_source,passed=True)
        (W/'results'/(rid+'-summary.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(run=rid,restored=True,artifacts=outputs)),flush=True)


if __name__=='__main__':main()
