#!/usr/bin/env python3
"""Balanced immutable DMA-BUF trials, actual environment checks and exact-output controls."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
from dma_research import SOURCE, identity, private_config
from research_window import Window, W


def assignments(values):
    result={}
    for text in values:
        if not re.fullmatch(r'TF_(?:COLL_BULK(?:_[A-Z0-9_]+)?|DS_[A-Z0-9_]+)=[A-Za-z0-9_-]+',text):
            raise ValueError('Only literal experimental settings are accepted')
        key,value=text.split('=',1)
        if key in result:raise ValueError('Duplicate setting')
        result[key]=value
    return result


def effective(run,expected):
    program=('import json;from pathlib import Path;'
        'p=Path.home()/"tfp/prefill-optimization/runs"/'+repr(run)+';'
        'rank=1 if str(Path.home()).endswith("andromeda")else 0;'
        'pid=int((p/f"rank{rank}.pid").read_text());'
        'env=dict(x.decode().split("=",1)for x in(Path("/proc")/str(pid)/"environ").read_bytes().split(b"\\0")if b"="in x);'
        'expected='+repr(expected)+';'
        'assert all(env.get(k)==v for k,v in expected.items()),{k:env.get(k)for k in expected};'
        'print(json.dumps({"rank":rank,"effective":{k:env[k]for k in expected}}))')
    result=[]
    for rank in(0,1):
        command=[sys.executable,'-c',program]if rank==1 else['ssh','-o','BatchMode=yes','node0','python3 -c '+shlex.quote(program)]
        result.append(json.loads(subprocess.check_output(command,text=True,timeout=15)))
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--a-bundle',default='rdma-overlap-cadence');p.add_argument('--b-bundle',default='rdma-overlap-cadence')
    p.add_argument('--a-env',action='append',default=[]);p.add_argument('--b-env',action='append',default=[])
    p.add_argument('--order',choices=('AB','BA'),required=True);p.add_argument('--label',required=True)
    p.add_argument('--sizes',default='4096,16384,32768,65536');p.add_argument('--reps',type=int,choices=(1,3),default=3)
    p.add_argument('--family',choices=('code','docs'),default='code');p.add_argument('--seed',type=int,default=20261205)
    p.add_argument('--api',action='store_true');a=p.parse_args()
    for name in(a.a_bundle,a.b_bundle,a.label):
        if not re.fullmatch('[A-Za-z0-9_-]+',name):raise ValueError('Literal labels required')
    sizes=list(map(int,a.sizes.split(',')));settings={'A':assignments(a.a_env),'B':assignments(a.b_env)}
    manifest=json.loads((W/'benchmarks/realtext-v1/manifest.json').read_text())
    for n in sizes:
        record=next(r for r in manifest['records']if r['family']==a.family and r['seed']==a.seed and r['tokens']==n)
        if hashlib.sha256(Path(record['path']).read_bytes()).hexdigest()!=record['sha256']:raise RuntimeError('Fixture changed')
    commit=identity();rid='dma-gain-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+a.label+'-'+a.order
    outputs=[];logs={};hashes={};blocks=[]
    with Window(rid)as window:
        recovery=json.loads(window.path.read_text())['recovery_config'];window.sample(rid)
        for mode in a.order:
            bundle=a.a_bundle if mode=='A'else a.b_bundle;run=rid+'-'+mode
            config=W/'config'/(run+'.conf');text=private_config(recovery,bundle,run,[])
            # Append after the existing wrapper's settings: prepending env would be overwritten by its inner env.
            flags=' '.join(k+'='+v for k,v in settings[mode].items())
            if flags:
                for rank in(0,1):text+=f'WRAP{rank}="${{WRAP{rank}}} /usr/bin/env {flags}"\n'
            config.write_text(text);config.chmod(0o600)
            window.run(['scp','-q',str(config),'node0:tfp/prefill-optimization/config/'],'copy-'+mode,15)
            window.start(config,run)
            expected={'TF_COLL_BULK':'rdma_dmabuf','TF_COLL_BULK_PROGRESS':'worker','TF_COLL_BULK_INFLIGHT':'2',
                'TF_COLL_BULK_SCHED':'oldest_first','TF_COLL_BULK_CHUNK_MIB':'4','TF_COLL_BULK_WINDOW':'4',
                'TF_COLL_BULK_SIGNAL_EVERY':'1','TF_COLL_BULK_CPU':'7','TF_COLL_BULK_PRODUCER_POLL_US':'0'}
            expected.update(settings[mode]);verified=effective(run,expected)
            block=[]
            for n in sizes:
                for rep in range(a.reps+1):
                    fixture=W/'benchmarks/realtext-v1'/a.family/str(a.seed)/f'{n}.json'
                    out=W/'results'/f'{run}-{n}-{rep}.json'
                    program=('import json;from pathlib import Path;from prefill_bench import run;'
                        'ids=json.loads(Path('+repr(str(fixture))+').read_text());'
                        'r=run("http://192.168.100.79:8181",ids,'+repr(run)+',max_tokens=64);'
                        'assert r["cached_tokens"]==0;Path('+repr(str(out))+').write_text(json.dumps(r));'
                        'print(json.dumps({k:r[k]for k in("prompt_tokens","engine_prefill_tps","ttft_seconds")}))')
                    env=os.environ.copy();env['PYTHONPATH']=str(W/'scripts');budget=n/800+15
                    window.run([sys.executable,'-c',program],f'{mode}-{n}-{rep}',budget,env=env,minimum=budget+45)
                    row=json.loads(out.read_text());value=(row['input_sha256'],row['token_ids_sha256'])
                    if n in hashes and hashes[n]!=value:raise RuntimeError('Exact output changed')
                    hashes[n]=value
                    row.update(mode=mode,warmup=rep==0,repetition=rep,resource_run=rid,bundle=bundle,settings=settings[mode],
                        controller_commit=commit,config_sha256=hashlib.sha256(config.read_bytes()).hexdigest())
                    out.write_text(json.dumps(row,indent=2));outputs.append(row);block.append(row)
            if a.api and mode=='B':
                cases='health,probe,repeat,stream_equal,short,system_multi,tools,json,thinking,stop,max_tokens,seeded,concurrent,cancel,drafts,drafts_budget,drafts_eos,drafts_cancel,drafts_accounting'
                window.run([sys.executable,str(SOURCE/'tools/dsv41-hip/qual/serve_qual.py'),'http://192.168.100.79:8181',
                    str(W/'results'/(run+'-api.json')),'--model','DeepSeek V4.1 Flash','--context','1046510','--drafts','1','--long','1','--cases',cases],
                    'api-'+mode,130,minimum=150)
            window.stop(config,run)
            window.run(['scp','-q',f'node0:tfp/prefill-optimization/runs/{run}/rank0.log',str(W/'profiles'/(run+'-rank0.log'))],'log-'+mode,15)
            (W/'profiles'/(run+'-rank1.log')).write_bytes((W/'runs'/run/'rank1.log').read_bytes())
            entries=[json.loads(line)for line in(W/'profiles'/(run+'-rank0.log')).read_text().splitlines()if line.startswith('{"prompt_logits"')]
            entries=[e for e in entries if e['rows']in sizes][:len(block)]
            if [e['rows']for e in entries]!=[r['prompt_tokens']for r in block]:raise RuntimeError('Incomplete full-logit records')
            logs[mode]=[e['sha256']for e in entries]
            blocks.append(dict(mode=mode,bundle=bundle,effective=verified,results=[r['prompt_tokens']for r in block]))
        if logs['A']!=logs['B']:raise RuntimeError('Full FP32 vocabulary logits changed')
        summary=[]
        for n in sizes:
            cells={mode:dict(median_tps=statistics.median(r['engine_prefill_tps']for r in outputs if r['mode']==mode and r['prompt_tokens']==n and not r['warmup']),
                median_ttft=statistics.median(r['ttft_seconds']for r in outputs if r['mode']==mode and r['prompt_tokens']==n and not r['warmup']))for mode in('A','B')}
            summary.append(dict(tokens=n,modes=cells,throughput_gain_percent=100*(cells['B']['median_tps']/cells['A']['median_tps']-1)))
        report=dict(run=rid,controller_commit=commit,order=a.order,blocks=blocks,summary=summary,full_logits_equal=True,
            limits='One half of ABBA. First request per size/process is a declared warmup; filesystem caches unpurged. Confidence and efficiency require the reversed-order run and resource analysis.')
        (W/'results'/(rid+'-summary.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
