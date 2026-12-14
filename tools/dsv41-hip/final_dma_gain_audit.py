#!/usr/bin/env python3
"""Read-only final recovery, matching-source and optional-artifact integrity audit."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import live_state
from research_window import W

SOURCE=Path(__file__).resolve().parents[2]
BUILD='7c845b73210d63aa71094fb6385dc3afce703ac8'
CHECK=r'''
import hashlib,json,subprocess
from pathlib import Path
h=Path.home();w=h/'tfp/prefill-optimization';p=w/'deploy/dma-adaptive-cadence-v1';s=w/'worktree'
d=json.loads((p/'DEPLOY.json').read_text());assert d['commit']=='7c845b73210d63aa71094fb6385dc3afce703ac8'
native=json.loads((p/'NATIVE-SHA256.json').read_text())
assert all(hashlib.sha256((p/n).read_bytes()).hexdigest()==v for n,v in native.items())
source=json.loads((p/'source/SOURCE.json').read_text())
assert source['commit']==d['commit']
assert all(hashlib.sha256((p/'source'/n).read_bytes()).hexdigest()==v for n,v in source['files'].items())
def git(*args):return subprocess.check_output(['git','-C',str(s),*args],text=True).strip()
assert git('branch','--show-current')=='jmejiaperez'
assert not git('status','--porcelain')
# No native source change after the immutable compiled identity.
subprocess.run(['git','-C',str(s),'diff','--quiet',d['commit'],'HEAD','--','zig'],check=True)
configs={}
for name in ('strixfold-prefill-speed-7c845b73210d.conf','strixfold-prefill-cpu-7c845b73210d.conf',
             'strixfold-dma-off-7c845b73210d.conf','strixfold-dma-on-7c845b73210d.conf'):
 c=w/'config'/name
 if c.exists():configs[name]=hashlib.sha256(c.read_bytes()).hexdigest()
frozen=s/'tools/dsv41-hip/performance/original-production.json'
f=json.loads(frozen.read_text());a=h/'tfp/deploy-1m-vision/19e0e7d66b38'
assert f['commit']=='19e0e7d66b3871b05ffea02f7f80d0ef652c1a66'
assert len(f['native_files'])==225
assert all(hashlib.sha256((a/n).read_bytes()).hexdigest()==v for n,v in f['native_files'].items())
config_sha=hashlib.sha256((h/'tfp/run/conf/production-vision.conf').read_bytes()).hexdigest()
assert config_sha==f['original_config_sha256']=='12cd2ca91827dc2a039bd9675365f48be95a16506285785cda13d04c3132c315'
original=dict(commit=f['commit'],native_files=225,original_config_sha256=config_sha,all_frozen_files_unchanged=True)
print(json.dumps(dict(native_commit=d['commit'],native_files=len(native),source_files=len(source['files']),source_archive_sha256=source['archive_sha256'],development_commit=git('rev-parse','HEAD'),development_tree=git('rev-parse','HEAD^{tree}'),development_clean=True,prepared_config_sha256=configs,original_reference=original)))
'''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,required=True,help='Captured actual active6f snapshot, not the historical19e deployment')
    p.add_argument('--output',type=Path)
    a=p.parse_args();recovery=live_state.verify(a.baseline)
    identities={}
    for host in ('andromeda','vivian'):
        cmd=['python3','-'] if host=='andromeda' else ['ssh','-o','BatchMode=yes','node0','python3','-']
        r=subprocess.run(cmd,input=CHECK,text=True,capture_output=True,check=True,timeout=45)
        identities[host]=json.loads(r.stdout)
    if identities['andromeda']!=identities['vivian']:
        raise RuntimeError('Matching native/source/development/config identities differ')
    current=subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True).strip()
    if current!=identities['andromeda']['development_commit']:
        raise RuntimeError('Run the final audit from the delivered matching source')
    result=dict(schema='strixfold-dma-gain-final-audit/1',passed=True,
                utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                baseline_snapshot=str(a.baseline),recovery=recovery,identities=identities,
                limits='Read-only identity/recovery checks. Does not promote a candidate, prove every workload or replace numerical/performance qualification. Original source checkouts intentionally preserved separately.')
    out=a.output or W/'results'/('dma-gain-final-audit-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
    with out.open('x')as f:json.dump(result,f,indent=2);f.write('\n')
    out.chmod(0o600)
    print(json.dumps(dict(passed=True,output=str(out),development_commit=current,
                         native_commit=BUILD,recovered_commit=recovery['hosts']['andromeda']['commit'])))

if __name__=='__main__':main()
