#!/usr/bin/env python3
"""Mirror the clean committed jmejiaperez checkout via SCP, without touching original trees."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

SOURCE=Path(__file__).resolve().parents[2]
W=Path.home()/'tfp/prefill-optimization'


def git(*args):
    return subprocess.check_output(['git','-C',str(SOURCE),*args],text=True).strip()


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    if git('branch','--show-current')!='jmejiaperez' or git('status','--porcelain'):
        raise SystemExit('Run from a clean committed jmejiaperez checkout.')
    commit=git('rev-parse','HEAD');tree=git('rev-parse','HEAD^{tree}')
    bundle=W/'patches'/('jmejiaperez-'+commit+'.bundle')
    if not bundle.exists():
        refs=['jmejiaperez']
        for branch in ('perf/dmabuf-adaptive-cadence','perf/dmabuf-engram-steal','perf/dmabuf-kernel-gain'):
            if subprocess.run(['git','-C',str(SOURCE),'show-ref','--verify','--quiet','refs/heads/'+branch]).returncode==0:
                refs.append(branch)
        subprocess.run(['git','-C',str(SOURCE),'bundle','create',str(bundle),*refs],check=True)
    subprocess.run(['git','-C',str(SOURCE),'bundle','verify',str(bundle)],check=True,capture_output=True)
    digest=hashlib.sha256(bundle.read_bytes()).hexdigest()
    subprocess.run(['ssh','-o','BatchMode=yes','node0','mkdir','-p','tfp/prefill-optimization/patches'],check=True,timeout=15)
    subprocess.run(['scp','-q',str(bundle),'node0:tfp/prefill-optimization/patches/'],check=True,timeout=60)
    program='''import hashlib,json,subprocess
from pathlib import Path
w=Path.home()/'tfp/prefill-optimization'
b=w/'patches'/BUNDLE_NAME
assert hashlib.sha256(b.read_bytes()).hexdigest()==DIGEST,'Bundle integrity mismatch'
p=w/'worktree'
def git(*args):return subprocess.check_output(['git','-C',str(p),*args],text=True).strip()
if p.exists():
    assert (p/'.git').exists(),'Existing destination is not our checkout; refuse overwrite'
    assert git('branch','--show-current')=='jmejiaperez','Different destination branch'
    assert not git('status','--porcelain'),'Destination has local changes; preserve them'
    subprocess.run(['git','-C',str(p),'fetch',str(b),'refs/heads/jmejiaperez:refs/remotes/local-mirror/jmejiaperez'],check=True)
    subprocess.run(['git','-C',str(p),'merge','--ff-only','refs/remotes/local-mirror/jmejiaperez'],check=True)
else:
    subprocess.run(['git','clone','--branch','jmejiaperez',str(b),str(p)],check=True)
assert git('rev-parse','HEAD')==COMMIT
assert git('rev-parse','HEAD^{tree}')==TREE
assert not git('status','--porcelain')
print(json.dumps(dict(commit=COMMIT,tree=TREE,branch='jmejiaperez',checkout=str(p),clean=True,bundle_sha256=DIGEST)))
'''
    # Replace only unique parameter tokens, using Python literals rather than shell interpolation.
    for key,value in (('BUNDLE_NAME',bundle.name),('DIGEST',digest),('COMMIT',commit),('TREE',tree)):
        program=program.replace(key,repr(value))
    remote=subprocess.run(['ssh','-o','BatchMode=yes','node0','python3 -'],input=program,text=True,capture_output=True,check=True,timeout=90)
    result=json.loads(remote.stdout.splitlines()[-1])
    if git('rev-parse','HEAD')!=commit or git('status','--porcelain'):
        raise RuntimeError('Local checkout changed while mirroring')
    result.update(local_checkout=str(SOURCE),bundle=str(bundle),original_checkouts_untouched=True)
    out=W/'results'/('source-mirror-'+commit+'.json');out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':main()
