#!/usr/bin/env python3
"""Final fixed-startup ABBA: captured6f baseline versus selected partial-producer profile."""
import argparse,datetime,hashlib,json,math,os,re,statistics,sys
from dma_gain_trial import effective
from dma_research import SOURCE,identity,private_config
from research_window import Window,W


def main():
 p=argparse.ArgumentParser();p.add_argument('--bundle',default='dma-adaptive-cadence-v1');p.add_argument('--tiles',type=int,choices=(2,4),required=True)
 p.add_argument('--tokens',type=int,choices=(32768,65536),required=True);p.add_argument('--api',action='store_true');p.add_argument('--reps',type=int,choices=(1,3),default=3);a=p.parse_args();commit=identity()
 rid='dma-static-final-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+f'-{a.tokens}-tiles{a.tiles}';rows=[];exact={};logits={};all_effective=[];api_config=None
 with Window(rid)as window:
  recovery=json.loads(window.path.read_text())['recovery_config'];window.sample(rid)
  for block,mode in enumerate(('A','B','B','A')):
   seed=20261205+block//2;bundle='rdma-overlap-cadence'if mode=='A'else a.bundle;run=rid+f'-block{block}-{mode}'
   settings={'TF_COLL_BULK_PRODUCER_POLL_US':'0','TF_COLL_BULK_PRODUCER_TILES':'1'if mode=='A'else str(a.tiles),'TF_COLL_BULK_PRODUCER_POLL_MIN_ROWS':'0'}
   config=W/'config'/(run+'.conf');text=private_config(recovery,bundle,run,[])
   flags=' '.join(k+'='+v for k,v in settings.items())
   for rank in(0,1):text+=f'WRAP{rank}="${{WRAP{rank}}} /usr/bin/env -u TF_COLL_BULK_PRODUCER_POLL_FILE -u TF_DS_PREFILL_PRODUCER_TILES_FILE {flags}"\n'
   config.write_text(text);config.chmod(0o600);window.run(['scp','-q',str(config),'node0:tfp/prefill-optimization/config/'],'copy-'+str(block),15);window.start(config,run)
   verified=effective(run,settings|{'TF_COLL_BULK':'rdma_dmabuf','TF_COLL_BULK_CHUNK_MIB':'4','TF_COLL_BULK_WINDOW':'4'});all_effective.append(dict(block=block,mode=mode,settings=verified))
   for rep in range(a.reps+1):
    out=W/'results'/f'{run}-{rep}.json';fixture=W/'benchmarks/realtext-v1/code'/str(seed)/(str(a.tokens)+'.json')
    program=('import json;from pathlib import Path;from prefill_bench import run;ids=json.loads(Path('+repr(str(fixture))+').read_text());r=run("http://192.168.100.79:8181",ids,'+repr(run)+',max_tokens=64);assert r["cached_tokens"]==0;Path('+repr(str(out))+').write_text(json.dumps(r))')
    env=os.environ.copy();env['PYTHONPATH']=str(W/'scripts');window.run([sys.executable,'-c',program],f'case-{block}-{rep}',105,env=env,minimum=65)
    row=json.loads(out.read_text());row.update(resource_run=rid,mode=mode,block=block,repetition=rep,warmup=rep==0,seed=seed,bundle=bundle,tiles=1 if mode=='A'else a.tiles,controller_commit=commit,native_commit=json.loads((W/'deploy'/bundle/'DEPLOY.json').read_text())['commit'],config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest())
    if seed in exact and exact[seed]!=row['token_ids_sha256']:raise RuntimeError('Fixed-startup generated tokens changed')
    exact[seed]=row['token_ids_sha256'];out.write_text(json.dumps(row,indent=2));rows.append(row)
   if mode=='B':api_config=config
   window.stop(config,run);log=W/'profiles'/(run+'-rank0.log');window.run(['scp','-q',f'node0:tfp/prefill-optimization/runs/{run}/rank0.log',str(log)],'log-'+str(block),15)
   (W/'profiles'/(run+'-rank1.log')).write_bytes((W/'runs'/run/'rank1.log').read_bytes())
   entries=[json.loads(l)for l in log.read_text().splitlines()if l.startswith('{"prompt_logits"')and json.loads(l)['rows']==a.tokens][:a.reps+1]
   if len(entries)!=a.reps+1:raise RuntimeError('Incomplete fixed-startup logits')
   for entry in entries:
    if seed in logits and entry['sha256']!=logits[seed]:raise RuntimeError('Fixed-startup full FP32 vocabulary logits changed')
    logits[seed]=entry['sha256']
   if mode=='B'and not re.search(r'bulk_rdma_tiles prepared_gathers=[1-9][0-9]*',log.read_text()):raise RuntimeError('No actual partial producers in fixed-startup candidate')
  # Keep functional-test work outside all ABBA timing blocks, so it cannot alter the last control's cache/thermal state.
  if a.api:
   if api_config is None:raise RuntimeError('Missing fixed candidate configuration')
   api_run=rid+'-api';window.start(api_config,api_run)
   effective(api_run,{'TF_COLL_BULK':'rdma_dmabuf','TF_COLL_BULK_PRODUCER_TILES':str(a.tiles)})
   cases='health,probe,repeat,stream_equal,short,system_multi,tools,json,thinking,stop,max_tokens,seeded,concurrent,cancel,drafts,drafts_budget,drafts_eos,drafts_cancel,drafts_accounting'
   window.run([sys.executable,str(SOURCE/'tools/dsv41-hip/qual/serve_qual.py'),'http://192.168.100.79:8181',str(W/'results'/(rid+'-api.json')),'--model','DeepSeek V4.1 Flash','--context','1046510','--drafts','1','--long','1','--cases',cases],'api',130,minimum=150)
   window.stop(api_config,api_run)
  summaries={}
  for mode in('A','B'):
   rs=[r for r in rows if r['mode']==mode and not r['warmup']]
   summaries[mode]=dict(samples=len(rs),median_tps=statistics.median(r['engine_prefill_tps']for r in rs),median_ttft=statistics.median(r['ttft_seconds']for r in rs),min_tps=min(r['engine_prefill_tps']for r in rs),max_tps=max(r['engine_prefill_tps']for r in rs))
  effects=[]
  for seed in(20261205,20261206):
   by={m:[r for r in rows if r['seed']==seed and r['mode']==m and not r['warmup']]for m in('A','B')}
   effects.append(statistics.mean(math.log(b['engine_prefill_tps']/x['engine_prefill_tps'])for x,b in zip(by['A'],by['B'])))
  mean=statistics.mean(effects);margin=12.706205*statistics.stdev(effects)/math.sqrt(2)
  report=dict(run=rid,tokens=a.tokens,tiles=a.tiles,candidate_bundle=a.bundle,reps_per_process=a.reps,controller_commit=commit,summary=summaries,effective=all_effective,
   paired_effect_percent=100*math.expm1(mean),ci95_process_pair_percent=[100*math.expm1(mean-margin),100*math.expm1(mean+margin)],exact_tokens=True,full_logits_equal=True,
   limits=f'Four fixed-startup processes in ABBA order, {a.reps} measured repeats after one retained per-process warmup, two matched process/seed pairs. Student-t CI clusters by process pair (only2clusters). Public static settings, no private control-file reads. Engine caches0; filesystem unpurged. Compare full FP32 logits and every generated token. No automatic production promotion.')
  (W/'results'/(rid+'-summary.json')).write_text(json.dumps(report,indent=2))
 print(json.dumps(report),flush=True)

if __name__=='__main__':main()
