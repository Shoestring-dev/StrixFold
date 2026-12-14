#!/usr/bin/env python3
"""Untraced same-process screening of exact Engram delegation; original rows/precision/capacity retained."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
from dma_research import SOURCE, identity, private_config
from helper_trial import set_mode
from research_window import Window, W


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bundle',default='dma-engram-helper-v4')
    p.add_argument('--heads',type=int,choices=(2,4,6,8),default=4)
    p.add_argument('--family',choices=('code','docs','spark'),default='code')
    p.add_argument('--seed',type=int,choices=(20261205,20261206,20261207),default=20261207)
    p.add_argument('--sizes',default='32768,65536')
    p.add_argument('--balanced',action='store_true',help='Six measured samples per mode instead of the three-sample screen')
    a=p.parse_args()
    commit=identity()
    qualified=[json.loads(path.read_text()) for path in(W/'results').glob('dma-helper-*-qual.json')]
    if not any(q['bundle']==a.bundle and q['heads']==a.heads and q['full_logits_equal'] and q['original_4k_golden_matches'] for q in qualified):
        raise RuntimeError('Require model-level raw/logit qualification for this bundle and head count')
    rid='dma-helper-screen-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    relative='tfp/prefill-optimization/config/'+rid+'.flag'
    flag=Path.home()/relative
    with flag.open('xb')as out:out.write(b'0')
    flag.chmod(0o600)
    subprocess.run(['scp','-q',str(flag),'node0:'+relative],check=True,timeout=20)
    cases=[(4096,0,True),(4096,1,True)]
    for at,size in enumerate(map(int,a.sizes.split(','))):
        modes=[0,1,1,0,0,1] if not a.balanced else [0,1,1,0,1,0,0,1,0,1,1,0]
        if at%2:modes=[1-mode for mode in modes]
        cases.extend((size,mode,False)for mode in modes)
    public_manifest=None
    if a.family=='spark':
        public_manifest=json.loads((W/'benchmarks/spark-method/manifest.json').read_text())
        for size in map(int,a.sizes.split(',')):
            record=next(r for r in public_manifest['records']if r['prompt_tokens']==size)
            if hashlib.sha256(Path(record['input']).read_bytes()).hexdigest()!=record['input_sha256']:
                raise RuntimeError('Pinned public corpus changed')
    results=[]
    with Window(rid)as window:
        recovery=json.loads(window.path.read_text())['recovery_config']
        extra=['TF_DS_ENGRAM_HELPER_HEADS='+str(a.heads),'TF_DS_ENGRAM_HELPER_VERIFY=0',
               'TF_DS_ENGRAM_HELPER_FILE=$HOME/'+relative]
        config=W/'config'/(rid+'.conf');config.write_text(private_config(recovery,a.bundle,rid,extra));config.chmod(0o600)
        window.run(['scp','-q',str(config),'node0:tfp/prefill-optimization/config/'],'config-copy',15)
        window.sample(rid);window.start(config,rid)
        for index,(size,mode,warmup)in enumerate(cases):
            set_mode(relative,mode)
            fixture=(W/'benchmarks/realtext-v1/code/20261205/4096.json' if warmup and a.family=='spark' else
                     W/'benchmarks/spark-method'/f'{size}.json' if a.family=='spark' else
                     W/'benchmarks/realtext-v1'/a.family/str(a.seed)/(str(size)+'.json'))
            out=W/'results'/f'{rid}-{index:02}-mode{mode}.json'
            program=('import json;from pathlib import Path;from prefill_bench import run;'
                     'ids=json.loads(Path('+repr(str(fixture))+').read_text());'
                     'r=run("http://192.168.100.79:8181",ids,'+repr(rid)+',max_tokens=64);'
                     'assert r["cached_tokens"]==0;Path('+repr(str(out))+').write_text(json.dumps(r));'
                     'print(json.dumps({k:r[k]for k in("prompt_tokens","engine_prefill_tps","ttft_seconds")}))')
            env=os.environ.copy();env['PYTHONPATH']=str(W/'scripts')
            estimate=size/(650 if a.family=='spark' else 900)+15
            window.run([sys.executable,'-c',program],f'measure-{index:02}-mode{mode}',estimate,env=env,minimum=estimate+45)
            row=json.loads(out.read_text());row.update(mode=mode,warmup=warmup,heads=a.heads,owner_raw_rereads=False,
                family=a.family,seed=None if a.family=='spark' else a.seed,input_file_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),source_commit=json.loads((W/'deploy'/a.bundle/'DEPLOY.json').read_text())['commit'])
            out.write_text(json.dumps(row,indent=2));results.append(row)
        summary=[]
        for size in map(int,a.sizes.split(',')):
            by={mode:[r for r in results if not r['warmup']and r['prompt_tokens']==size and r['mode']==mode]for mode in(0,1)}
            if len({r['token_ids_sha256']for rows in by.values()for r in rows})!=1:raise RuntimeError('Screen output changed across repetitions/modes')
            cells={mode:dict(samples=len(rows),median_tps=statistics.median(r['engine_prefill_tps']for r in rows),
                 min_tps=min(r['engine_prefill_tps']for r in rows),max_tps=max(r['engine_prefill_tps']for r in rows),
                 median_ttft=statistics.median(r['ttft_seconds']for r in rows))for mode,rows in by.items()}
            summary.append(dict(tokens=size,modes=cells,throughput_improvement_percent=100*(cells[1]['median_tps']/cells[0]['median_tps']-1),
                                ttft_reduction_percent=100*(1-cells[1]['median_ttft']/cells[0]['median_ttft'])))
        window.stop(config,rid)
        window.run(['scp','-q',f'node0:tfp/prefill-optimization/runs/{rid}/rank0.log',str(W/'profiles'/(rid+'-rank0.log'))],'rank0-log',20)
        (W/'profiles'/(rid+'-rank1.log')).write_bytes((W/'runs'/rid/'rank1.log').read_bytes())
        report=dict(run=rid,bundle=a.bundle,controller_commit=commit,heads=a.heads,family=a.family,seed=None if a.family=='spark' else a.seed,public_source=public_manifest['source']if public_manifest else None,summary=summary,
            diagnostic=False,design='Same native processes, separate uncached requests, balanced mode order, first4K per mode warmups separate',
            limits='Mode0 keeps a small RC job-header handshake for same-process comparison. A retention result also needs an original6f control, fresh-text and concurrency/decode gates. Filesystem caches unpurged; repeated-prefix and first-look performance are separate classes.')
        (W/'results'/(rid+'-summary.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
