#!/usr/bin/env python3
"""Conditional fixed16MiB-flight geometry screen with partial producers and exact outputs."""
import argparse,datetime,hashlib,json,os,re,statistics,sys
from dma_gain_trial import effective
from dma_research import SOURCE,identity,private_config
from research_window import Window,W


def main():
 p=argparse.ArgumentParser();p.add_argument('--tiles',type=int,choices=(2,4),required=True);p.add_argument('--bundle',default='dma-producer-tiles-v2');a=p.parse_args();commit=identity()
 rid='dma-tile-geometry-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+f'-tiles{a.tiles}';rows=[];expected=None;logit=None
 with Window(rid)as window:
  recovery=json.loads(window.path.read_text())['recovery_config'];window.sample(rid)
  for chunk,depth in((2,8),(8,2)):
   prefix=W/'results'/(rid+f'-gate-{chunk}-{depth}')
   window.run([sys.executable,str(SOURCE/'tools/dsv41-hip/bulk_research.py'),'collective-pair','--bundle',a.bundle,'--modes','rdma_dmabuf','--bulk-progress','worker','--inflight','2','--schedule','oldest_first','--chunk-mib',str(chunk),'--window',str(depth),'--producer-tiles','4','--inplace','--reps','10','--warmups','3','--prefix',str(prefix)],f'gate-{chunk}-{depth}',135,minimum=200)
  for index,(chunk,depth)in enumerate(((4,4),(2,8),(8,2),(8,2),(2,8),(4,4))):
   run=rid+f'-block{index}';config=W/'config'/(run+'.conf');text=private_config(recovery,a.bundle,run,[])
   for rank in(0,1):text+=f'WRAP{rank}="${{WRAP{rank}}} /usr/bin/env TF_COLL_BULK_PRODUCER_TILES={a.tiles} TF_COLL_BULK_CHUNK_MIB={chunk} TF_COLL_BULK_WINDOW={depth}"\n'
   config.write_text(text);config.chmod(0o600);window.run(['scp','-q',str(config),'node0:tfp/prefill-optimization/config/'],'copy-'+str(index),15);window.start(config,run)
   verified=effective(run,{'TF_COLL_BULK':'rdma_dmabuf','TF_COLL_BULK_PRODUCER_TILES':str(a.tiles),'TF_COLL_BULK_CHUNK_MIB':str(chunk),'TF_COLL_BULK_WINDOW':str(depth)})
   for rep in range(4):
    out=W/'results'/f'{run}-{rep}.json';fixture=W/'benchmarks/realtext-v1/code/20261205/32768.json'
    program=('import json;from pathlib import Path;from prefill_bench import run;ids=json.loads(Path('+repr(str(fixture))+').read_text());r=run("http://192.168.100.79:8181",ids,'+repr(run)+',max_tokens=64);assert r["cached_tokens"]==0;Path('+repr(str(out))+').write_text(json.dumps(r))')
    env=os.environ.copy();env['PYTHONPATH']=str(W/'scripts');window.run([sys.executable,'-c',program],f'case-{index}-{rep}',70,env=env,minimum=90)
    row=json.loads(out.read_text());row.update(resource_run=rid,mode=f'{chunk}/{depth}',chunk_mib=chunk,window=depth,block=index,repetition=rep,warmup=rep==0,tiles=a.tiles,effective=verified,controller_commit=commit,native_commit=json.loads((W/'deploy'/a.bundle/'DEPLOY.json').read_text())['commit'],config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest())
    if expected is not None and expected!=row['token_ids_sha256']:raise RuntimeError('Geometry generated outputs changed')
    expected=row['token_ids_sha256'];out.write_text(json.dumps(row,indent=2));rows.append(row)
   window.stop(config,run);log=W/'profiles'/(run+'-rank0.log');window.run(['scp','-q',f'node0:tfp/prefill-optimization/runs/{run}/rank0.log',str(log)],'log-'+str(index),15)
   (W/'profiles'/(run+'-rank1.log')).write_bytes((W/'runs'/run/'rank1.log').read_bytes())
   entries=[json.loads(l)for l in log.read_text().splitlines()if l.startswith('{"prompt_logits"')and json.loads(l)['rows']==32768]
   if len(entries)!=4:raise RuntimeError('Incomplete geometry logits')
   for entry in entries:
    if logit is not None and entry['sha256']!=logit:raise RuntimeError('Geometry full FP32 vocabulary logits changed')
    logit=entry['sha256']
  stats={}
  for mode in('4/4','2/8','8/2'):
   rs=[r for r in rows if r['mode']==mode and not r['warmup']]
   stats[mode]=dict(samples=len(rs),median_tps=statistics.median(r['engine_prefill_tps']for r in rs),median_ttft=statistics.median(r['ttft_seconds']for r in rs),min_tps=min(r['engine_prefill_tps']for r in rs),max_tps=max(r['engine_prefill_tps']for r in rs))
  for mode,value in stats.items():value['throughput_change_percent']=100*(value['median_tps']/stats['4/4']['median_tps']-1)
  report=dict(run=rid,tiles=a.tiles,bundle=a.bundle,controller_commit=commit,summary=stats,exact_tokens=True,full_logits_equal=True,limits='Six observations per geometry in two process blocks with mirrored geometry order; first request of each process is an explicit retained warmup. Filesystem unpurged. This is a screen, not a confidence-qualified production setting; existing4/4 remains selected unless a follow-up proves a gain. Constant16MiB maximum in-flight bytes per ticket.')
  (W/'results'/(rid+'-summary.json')).write_text(json.dumps(report,indent=2))
 print(json.dumps(report),flush=True)

if __name__=='__main__':main()
