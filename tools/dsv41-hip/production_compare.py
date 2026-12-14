#!/usr/bin/env python3
"""Fixed original19e production versus current-branch DMA-off and DMA-on.

Uses existing immutable binaries. Restores the actual captured active service;
never overwrites the original deployment, configuration, models or cache roots.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

from dma_gain_trial import effective
from dma_research import identity
from research_window import W, Window

ORIGINAL='19e0e7d66b3871b05ffea02f7f80d0ef652c1a66'
CANDIDATE='7c845b73210d63aa71094fb6385dc3afce703ac8'
ORIGINAL_CONFIG='12cd2ca91827dc2a039bd9675365f48be95a16506285785cda13d04c3132c315'
PROFILES=('original','dma_off','dma_on')


def settings(mode):
    on=mode=='dma_on'
    return {'TF_COLL_BULK':'rdma_dmabuf'if on else'legacy',
            'TF_COLL_BULK_PROGRESS':'worker'if on else'inline',
            'TF_COLL_BULK_INFLIGHT':'2'if on else'1',
            'TF_COLL_BULK_SCHED':'oldest_first'if on else'round_robin',
            'TF_COLL_BULK_CHUNK_MIB':'4','TF_COLL_BULK_WINDOW':'4',
            'TF_COLL_BULK_SIGNAL_EVERY':'1','TF_COLL_BULK_CPU':'7',
            'TF_COLL_BULK_PRODUCER_POLL_US':'0','TF_COLL_BULK_PRODUCER_POLL_MIN_ROWS':'0',
            'TF_COLL_BULK_PRODUCER_FENCE':'event','TF_COLL_BULK_PRODUCER_TILES':'2'if on else'1'}


def config_text(original,mode,run):
    if mode not in PROFILES:raise ValueError('Unknown profile')
    deploy='tfp/deploy-1m-vision/19e0e7d66b38'if mode=='original'else'tfp/prefill-optimization/deploy/dma-adaptive-cadence-v1'
    text=original+f"\n# Private controlled measurement; original production is never edited.\nDEPLOY_DIR='$HOME/{deploy}'\n"
    text+=("SERVE_PORT=8181\nTP_PORT=29720\nTP_DATA_PORT=\nRUN_ROOT='$HOME/tfp/prefill-optimization/runs'\n"
           "PROMPT_CACHE_GIB=0\nPROMPT_DISK_GIB=0\n"
           f"PROMPT_DISK_DIR='$HOME/tfp/prefill-optimization/private-cache/{run}'\n"
           "COLL_STATS=1\nLOGITS_SHA=1\nREADY_TIMEOUT_S=150\nSTOP_TIMEOUT_S=20\nLOCK_WAIT_S=15\nLOCK_TRIES=1\nPROBE_TIMEOUT_S=45\n")
    flags=' '.join(k+'='+v for k,v in settings(mode).items())
    for rank in (0,1):
        text+=f'WRAP{rank}="${{WRAP{rank}:-}} /usr/bin/env -u TF_COLL_BULK_PRODUCER_POLL_FILE -u TF_DS_PREFILL_PRODUCER_TILES_FILE {flags}"\n'
    return text


def verify_artifacts():
    """Independent on-host hash checks before acquiring an engine window."""
    frozen=json.loads((Path(__file__).resolve().parent/'performance/original-production.json').read_text())
    assert frozen['commit']==ORIGINAL and frozen['original_config_sha256']==ORIGINAL_CONFIG
    program='''import hashlib,json
from pathlib import Path
h=Path.home();a=h/'tfp/deploy-1m-vision/19e0e7d66b38';d=json.loads((a/'DEPLOY.json').read_text());assert d['commit']=='''+repr(ORIGINAL)+'''
f={n:v for n,v in d['files'].items()if n.startswith('native-hip/')}
assert f=='''+repr(frozen['native_files'])+'''
assert len(f)==225 and all(hashlib.sha256((a/n).read_bytes()).hexdigest()==v for n,v in f.items())
c=h/'tfp/run/conf/production-vision.conf';assert hashlib.sha256(c.read_bytes()).hexdigest()=='''+repr(ORIGINAL_CONFIG)+'''
p=h/'tfp/prefill-optimization/deploy/dma-adaptive-cadence-v1';m=json.loads((p/'DEPLOY.json').read_text());assert m['commit']=='''+repr(CANDIDATE)+'''
f2=json.loads((p/'NATIVE-SHA256.json').read_text());assert all(hashlib.sha256((p/n).read_bytes()).hexdigest()==v for n,v in f2.items())
print(json.dumps(dict(original_commit=d['commit'],original_native_files=len(f),original_binary_sha256=f['native-hip/bin/tensorfold-native'],original_config_sha256=hashlib.sha256(c.read_bytes()).hexdigest(),candidate_commit=m['commit'],candidate_native_files=len(f2))))
'''
    out={}
    for host in ('andromeda','vivian'):
        cmd=[sys.executable,'-']if host=='andromeda'else['ssh','-o','BatchMode=yes','node0','python3','-']
        r=subprocess.run(cmd,input=program,text=True,capture_output=True,check=True,timeout=30)
        out[host]=json.loads(r.stdout)
    if out['andromeda']!=out['vivian']:raise RuntimeError('Artifact identities differ across hosts')
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sizes',required=True);p.add_argument('--order',choices=('ABC','CBA'),required=True)
    p.add_argument('--reps',type=int,choices=(1,3),default=3);p.add_argument('--seed',type=int,default=20261205)
    a=p.parse_args();sizes=[int(n)for n in a.sizes.split(',')]
    if sizes not in ([4096,8192,16384],[32768],[65536]):raise ValueError('Use a bounded declared context group')
    commit=identity();verified=verify_artifacts();manifest=json.loads((W/'benchmarks/realtext-v1/manifest.json').read_text())
    for n in sizes:
        entry=next(r for r in manifest['records']if r['family']=='code'and r['seed']==a.seed and r['tokens']==n)
        if hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest()!=entry['sha256']:raise RuntimeError('Frozen fixture changed')
    original=(Path.home()/'tfp/run/conf/production-vision.conf').read_text()
    run='production-compare-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+str(max(sizes))+'-'+a.order
    rows=[];token_hashes={};logit_hashes={};environments=[]
    with Window(run)as window:
        window.sample(run)
        for letter in a.order:
            mode=PROFILES[ord(letter)-ord('A')];rid=run+'-'+mode;config=W/'config'/(rid+'.conf')
            config.write_text(config_text(original,mode,rid));config.chmod(0o600)
            window.run(['scp','-q',str(config),'node0:tfp/prefill-optimization/config/'],'copy-'+mode,15)
            window.start(config,rid);environments.append(dict(mode=mode,effective=effective(rid,settings(mode))))
            for n in sizes:
                fixture=W/'benchmarks/realtext-v1/code'/str(a.seed)/(str(n)+'.json')
                for repetition in range(a.reps+1):
                    out=W/'results'/f'{rid}-{n}-{repetition}.json'
                    program=('import json;from pathlib import Path;from prefill_bench import run;'
                             'r=run("http://192.168.100.79:8181",json.loads(Path('+repr(str(fixture))+').read_text()),'+repr(rid)+',max_tokens=64);'
                             'assert r["cached_tokens"]==0;Path('+repr(str(out))+').write_text(json.dumps(r))')
                    env=os.environ.copy();env['PYTHONPATH']=str(W/'scripts')
                    window.run([sys.executable,'-c',program],f'request-{mode}-{n}-{repetition}',n/700+25,env=env,minimum=n/1000+20)
                    r=json.loads(out.read_text());ids=r['extras']['tensorfold']['token_ids']
                    if not ids or hashlib.sha256(json.dumps(ids).encode()).hexdigest()!=r['token_ids_sha256']:raise RuntimeError('Missing or inconsistent generated IDs')
                    if n in token_hashes and token_hashes[n]!=r['token_ids_sha256']:raise RuntimeError('Generated IDs differ from original production')
                    token_hashes[n]=r['token_ids_sha256']
                    r.update(mode=mode,warmup=repetition==0,repetition=repetition,resource_run=run,seed=a.seed,
                             source_commit=ORIGINAL if mode=='original'else CANDIDATE,controller_commit=commit,
                             fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),config_sha256=hashlib.sha256(config.read_bytes()).hexdigest())
                    out.write_text(json.dumps(r,indent=2));rows.append(r)
            window.stop(config,rid)
            log=W/'profiles'/(rid+'-rank0.log')
            window.run(['scp','-q',f'node0:tfp/prefill-optimization/runs/{rid}/rank0.log',str(log)],'log-'+mode,15)
            (W/'profiles'/(rid+'-rank1.log')).write_bytes((W/'runs'/rid/'rank1.log').read_bytes())
            entries=[json.loads(l)for l in log.read_text().splitlines()if l.startswith('{"prompt_logits"')and json.loads(l)['rows']in sizes]
            for n in sizes:
                same=[r for r in entries if r['rows']==n]
                if len(same)!=a.reps+1:raise RuntimeError('Incomplete prompt-end full vocabulary digest sequence')
                for entry in same:
                    if n in logit_hashes and logit_hashes[n]!=entry['sha256']:raise RuntimeError('Full FP32 prompt-end vocabulary differs from original production')
                    logit_hashes[n]=entry['sha256']
            if mode=='dma_on'and not re.search(r'bulk_rdma_tiles prepared_gathers=[1-9][0-9]*',log.read_text()):raise RuntimeError('Candidate did not execute producer regions')
        summary={}
        for n in sizes:
            summary[n]={}
            for mode in PROFILES:
                measured=[r for r in rows if r['mode']==mode and r['prompt_tokens']==n and not r['warmup']]
                summary[n][mode]=dict(samples=len(measured),median_tps=statistics.median(r['engine_prefill_tps']for r in measured),median_ttft=statistics.median(r['ttft_seconds']for r in measured),min_tps=min(r['engine_prefill_tps']for r in measured),max_tps=max(r['engine_prefill_tps']for r in measured))
        result=dict(run=run,order=a.order,seed=a.seed,reps=a.reps,sizes=sizes,controller_commit=commit,artifacts=verified,
                    effective=environments,summary=summary,exact_generated_ids=True,full_final_vocabulary_equal=True,
                    original_reference=ORIGINAL,latest_native=CANDIDATE,
                    limits='Original19e remains the fixed reference. Existing native artifacts, no rebuild. Both prompt caches disabled; filesystem caches unpurged. One retained warmup/context/process. Same token-ID inputs/model/features/output reserve. Raw repeats are not independent process clusters. No deployment/default/cache-root mutation.')
        (W/'results'/(run+'-summary.json')).write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
