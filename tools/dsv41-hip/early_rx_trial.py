#!/usr/bin/env python3
"""Guarded exact-data qualification and AB/BA screening for independent RDMA RX readiness."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

SOURCE = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(SOURCE/'tools/dsv41-hip'))
from dma_research import identity, private_config
from research_window import Window, W


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bundle',default='dma-early-rx-v1')
    p.add_argument('--order',choices=('01','10'),default='01')
    p.add_argument('--micro',action='store_true')
    p.add_argument('--api',action='store_true')
    p.add_argument('--reps',type=int,choices=(1,3),default=3)
    a=p.parse_args()
    commit=identity()
    rid='dma-early-rx-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    outputs=[];goldens={};logits={}
    with Window(rid)as window:
        recovery=json.loads(window.path.read_text())['recovery_config']
        if a.micro:
            for mode in (0,1):
                command=[sys.executable,str(SOURCE/'tools/dsv41-hip/bulk_research.py'),'collective-pair',
                    '--bundle',a.bundle,'--modes','rdma_dmabuf','--bulk-progress','worker','--inflight','2',
                    '--schedule','oldest_first','--chunk-mib','4','--window','4','--signal-every','1',
                    '--reps','5','--warmups','2','--inplace','--prefix',str(W/'results'/f'{rid}-micro{mode}')]
                if mode:command+=['--early-rx']
                window.run(command,f'micro{mode}',120,minimum=650)
        window.sample(rid)
        for text in a.order:
            mode=int(text);run=rid+'-mode'+text
            config=W/'config'/(run+'.conf')
            config.write_text(private_config(recovery,a.bundle,run,['TF_COLL_BULK_EARLY_RX='+text]))
            config.chmod(0o600)
            window.run(['scp','-q',str(config),'node0:tfp/prefill-optimization/config/'],'copy'+text,15)
            window.start(config,run)
            fixtures=[(512,W/'benchmarks/realtext-v1/short/512/00.json',True),
                (4096,W/'benchmarks/realtext-v1/code/20261205/4096.json',True),
                (16384,W/'benchmarks/realtext-v1/code/20261205/16384.json',True)]
            for size in (32768,65536):
                fixtures.extend((size,W/'benchmarks/realtext-v1/code/20261207'/f'{size}.json',rep==0)
                                for rep in range(a.reps+1))
            for index,(size,fixture,warmup)in enumerate(fixtures):
                out=W/'results'/f'{run}-{index:02}.json'
                program=('import json;from pathlib import Path;from prefill_bench import run;'
                    'ids=json.loads(Path('+repr(str(fixture))+').read_text());'
                    'r=run("http://192.168.100.79:8181",ids,'+repr(run)+',max_tokens=64);'
                    'assert r["cached_tokens"]==0;Path('+repr(str(out))+').write_text(json.dumps(r));'
                    'print(json.dumps({k:r[k]for k in("prompt_tokens","engine_prefill_tps","ttft_seconds","token_ids_sha256")}))')
                env=os.environ.copy();env['PYTHONPATH']=str(W/'scripts')
                budget=size/900+15
                window.run([sys.executable,'-c',program],f'measure{mode}-{index:02}',budget,env=env,minimum=budget+45)
                row=json.loads(out.read_text())
                value=(row['input_sha256'],row['token_ids_sha256'])
                if size in goldens and goldens[size]!=value:raise RuntimeError('Generated token mismatch')
                goldens[size]=value
                row.update(mode=mode,warmup=warmup,corpus_seed=20261207 if size>=32768 else 20261205,
                    config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),bundle=a.bundle,
                    controller_commit=commit,source_commit=json.loads((W/'deploy'/a.bundle/'DEPLOY.json').read_text())['commit'])
                out.write_text(json.dumps(row,indent=2));outputs.append(row)
            if a.api and mode==1:
                cases='health,probe,repeat,stream_equal,short,system_multi,tools,json,thinking,stop,max_tokens,seeded,concurrent,cancel,drafts,drafts_budget,drafts_eos,drafts_cancel,drafts_accounting'
                window.run([sys.executable,str(SOURCE/'tools/dsv41-hip/qual/serve_qual.py'),
                    'http://192.168.100.79:8181',str(W/'results'/(run+'-api.json')),'--model','DeepSeek V4.1 Flash',
                    '--context','1046510','--drafts','1','--long','1','--cases',cases],'api',130,minimum=150)
            window.stop(config,run)
            window.run(['scp','-q',f'node0:tfp/prefill-optimization/runs/{run}/rank0.log',str(W/'profiles'/(run+'-rank0.log'))],'log'+text,15)
            (W/'profiles'/(run+'-rank1.log')).write_bytes((W/'runs'/run/'rank1.log').read_bytes())
            entries=[json.loads(line)for line in(W/'profiles'/(run+'-rank0.log')).read_text().splitlines()if line.startswith('{"prompt_logits"')]
            for size in (512,4096,16384,32768,65536):
                hashes=[e['sha256']for e in entries if e['rows']==size]
                # API checks may add unrelated sizes; compare the known fixture calls first.
                count=a.reps+1 if size>=32768 else 1
                hashes=hashes[:count]
                if len(hashes)!=count or len(set(hashes))!=1:raise RuntimeError('Full vocabulary logits are unstable')
                if size in logits and logits[size]!=hashes[0]:raise RuntimeError('Mode changed full vocabulary FP32 logits')
                logits[size]=hashes[0]
            if logits[4096]!='c73e67c2658419d01dc4f7bdfb2b95b150111a3dfb051a738174aecde0e9bc3b':
                raise RuntimeError('Original DMA-on 4K golden changed')
        summary=[]
        for size in (32768,65536):
            cells={mode:dict(median_tps=statistics.median(r['engine_prefill_tps']for r in outputs if r['prompt_tokens']==size and r['mode']==mode and not r['warmup']),
                median_ttft=statistics.median(r['ttft_seconds']for r in outputs if r['prompt_tokens']==size and r['mode']==mode and not r['warmup']))for mode in (0,1)}
            summary.append(dict(tokens=size,modes=cells,throughput_improvement_percent=100*(cells[1]['median_tps']/cells[0]['median_tps']-1)))
        report=dict(run=rid,bundle=a.bundle,order=a.order,reps=a.reps,summary=summary,full_logits=logits,passed=True,
            limits='Separate processes within one guarded window. First context repetition is a declared warmup. Require reversed-order confirmation and decode/concurrency/long-context gates before retention.')
        (W/'results'/(rid+'-summary.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
