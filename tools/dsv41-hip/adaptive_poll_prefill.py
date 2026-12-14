#!/usr/bin/env python3
"""Balanced same-process producer-cadence trials, paired exact inputs and full FP32 vocabulary hashes."""
import argparse,datetime,hashlib,json,math,os,re,statistics,sys
from pathlib import Path
from dma_gain_trial import effective
from dma_research import SOURCE,identity,private_config
from poll_client import set_poll
from research_window import Window,W


def effect(values):
 n=len(values);mean=statistics.mean(values)
 ci=None
 if n>1:
  t={1:12.706205,2:4.302653}[n-1]
  margin=t*statistics.stdev(values)/math.sqrt(n)
  ci=[100*math.expm1(mean-margin),100*math.expm1(mean+margin)]
 return dict(blocks=n,change_percent=100*math.expm1(mean),ci95_percent=ci)


def main():
 p=argparse.ArgumentParser()
 p.add_argument('--bundle',default='dma-adaptive-cadence-v1')
 p.add_argument('--value',type=int,choices=(10,25),default=25)
 p.add_argument('--sizes',default='4096,8192,16384,32768')
 p.add_argument('--pairs',type=int,choices=(2,4,6,12),default=6)
 p.add_argument('--min-rows',type=int,choices=(0,2048),default=2048);p.add_argument('--tiles',type=int,choices=(1,2,4),default=1)
 p.add_argument('--reverse',action='store_true')
 p.add_argument('--api',action='store_true')
 a=p.parse_args()
 if not re.fullmatch('[A-Za-z0-9_-]+',a.bundle):raise ValueError('Literal bundle label required')
 sizes=list(map(int,a.sizes.split(',')));seeds=(20261205,20261206,20261207)[:min(3,a.pairs)]
 estimate=(sum(sizes)*(2*a.pairs+len(seeds))+8192)/1500+40+(100 if a.api else 0)
 if estimate>780:raise ValueError('Split sizes/pairs across bounded windows')
 gates=[json.loads(p.read_text())for p in(W/'results').glob('dma-tile-gates-*-summary.json')]
 if not any(g['bundle']==a.bundle and g.get('partial_failures_passed')for g in gates):raise RuntimeError('Require actual partial-publication failure gates for this bundle')
 commit=identity();rid='dma-adaptive-prefill-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+f'-poll{a.value}'+('-reverse'if a.reverse else '')
 relative='tfp/prefill-optimization/config/'+rid+'.flag';flag=Path.home()/relative
 with flag.open('xb')as out:out.write(b'00')
 flag.chmod(0o600)
 native=json.loads((W/'deploy'/a.bundle/'DEPLOY.json').read_text())['commit']
 fixture_manifest=json.loads((W/'benchmarks/realtext-v1/manifest.json').read_text())['records']
 def fixture(n,seed):
  record=next(r for r in fixture_manifest if r['family']=='code'and r['seed']==seed and r['tokens']==n)
  path=Path(record['path'])
  if hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:raise RuntimeError('Frozen input changed')
  return path
 cases=[(4096,seeds[0],count,True,-1)for count in(0,a.value)]
 for n in sizes:
  for seed_index,seed in enumerate(seeds):
   cases.append((n,seed,0,True,-1))
   for pair in range(seed_index,a.pairs,len(seeds)):
    order=(0,a.value)if(pair%2==0)^a.reverse else(a.value,0)
    cases.extend((n,seed,count,False,pair)for count in order)
 records=[];tokens={};logits={}
 with Window(rid)as window:
  recovery=json.loads(window.path.read_text())['recovery_config'];window.sample(rid)
  window.run(['scp','-q',str(flag),'node0:'+relative],'control-copy',15)
  config=W/'config'/(rid+'.conf');text=private_config(recovery,a.bundle,rid,[])
  for rank in(0,1):text+=f'WRAP{rank}="${{WRAP{rank}}} /usr/bin/env TF_COLL_BULK_PRODUCER_TILES={a.tiles} TF_COLL_BULK_PRODUCER_POLL_US={a.value} TF_COLL_BULK_PRODUCER_POLL_MIN_ROWS={a.min_rows} TF_COLL_BULK_PRODUCER_POLL_FILE=$HOME/{relative}"\n'
  config.write_text(text);config.chmod(0o600)
  window.run(['scp','-q',str(config),'node0:tfp/prefill-optimization/config/'],'config-copy',15)
  window.start(config,rid);verified=effective(rid,{'TF_COLL_BULK':'rdma_dmabuf','TF_COLL_BULK_PRODUCER_TILES':str(a.tiles),'TF_COLL_BULK_PRODUCER_POLL_US':str(a.value),'TF_COLL_BULK_PRODUCER_POLL_MIN_ROWS':str(a.min_rows)})
  for index,(n,seed,count,warmup,pair)in enumerate(cases):
   set_poll(relative,count);path=fixture(n,seed);out=W/'results'/f'{rid}-{index:03}-{n}-poll{count}.json'
   program=('import json;from pathlib import Path;from prefill_bench import run;'
    'ids=json.loads(Path('+repr(str(path))+').read_text());r=run("http://192.168.100.79:8181",ids,'+repr(rid)+',max_tokens=64);'
    'assert r["cached_tokens"]==0;Path('+repr(str(out))+').write_text(json.dumps(r));'
    'print(json.dumps({k:r[k]for k in("prompt_tokens","engine_prefill_tps","ttft_seconds")}))')
   env=os.environ.copy();env['PYTHONPATH']=str(W/'scripts');budget=n/800+15
   window.run([sys.executable,'-c',program],f'case-{index}',budget,env=env,minimum=budget+45)
   row=json.loads(out.read_text());row.update(mode='A'if count==0 else'B',poll_us=count,seed=seed,pair=pair,warmup=warmup,
    resource_run=rid,bundle=a.bundle,native_commit=native,controller_commit=commit,config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),fixture_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
   out.write_text(json.dumps(row,indent=2));records.append(row)
   key=(n,seed)
   if key in tokens and tokens[key]!=row['token_ids_sha256']:raise RuntimeError('Exact generated tokens changed')
   tokens[key]=row['token_ids_sha256']
  if a.api:
   set_poll(relative,a.value)
   cases_api='health,probe,repeat,stream_equal,short,system_multi,tools,json,thinking,stop,max_tokens,seeded,concurrent,cancel,drafts,drafts_budget,drafts_eos,drafts_cancel,drafts_accounting'
   window.run([sys.executable,str(SOURCE/'tools/dsv41-hip/qual/serve_qual.py'),'http://192.168.100.79:8181',str(W/'results'/(rid+'-api.json')),
    '--model','DeepSeek V4.1 Flash','--context','1046510','--drafts','1','--long','1','--cases',cases_api],'api',130,minimum=150)
  window.stop(config,rid)
  window.run(['scp','-q',f'node0:tfp/prefill-optimization/runs/{rid}/rank0.log',str(W/'profiles'/(rid+'-rank0.log'))],'rank0-log',15)
  (W/'profiles'/(rid+'-rank1.log')).write_bytes((W/'runs'/rid/'rank1.log').read_bytes())
  text=(W/'profiles'/(rid+'-rank0.log')).read_text();entries=[json.loads(l)for l in text.splitlines()if l.startswith('{"prompt_logits"')and json.loads(l)['rows']in{r['prompt_tokens']for r in records}][:len(records)]
  if len(entries)!=len(records):raise RuntimeError('Incomplete full-vocabulary logits')
  for entry,row in zip(entries,records):
   if entry['rows']!=row['prompt_tokens']:raise RuntimeError('Full-logit sequence mismatch')
   key=(row['prompt_tokens'],row['seed'])
   if key in logits and logits[key]!=entry['sha256']:raise RuntimeError('Full FP32 vocabulary logits changed')
   logits[key]=entry['sha256']
  stats=[]
  for n in sizes:
   cell=[r for r in records if r['prompt_tokens']==n and not r['warmup']];blocks=[]
   for seed in seeds:
    ratios=[]
    for pair in range(a.pairs):
     rows=[r for r in cell if r['seed']==seed and r['pair']==pair]
     if not rows:continue
     modes={r['mode']:r for r in rows}
     if len(modes)!=2:raise RuntimeError('Incomplete crossover pair')
     ratios.append(math.log(modes['B']['engine_prefill_tps']/modes['A']['engine_prefill_tps']))
    blocks.append(statistics.mean(ratios))
   values={mode:dict(median_tps=statistics.median(r['engine_prefill_tps']for r in cell if r['mode']==mode),
    median_ttft=statistics.median(r['ttft_seconds']for r in cell if r['mode']==mode),min_tps=min(r['engine_prefill_tps']for r in cell if r['mode']==mode),max_tps=max(r['engine_prefill_tps']for r in cell if r['mode']==mode))for mode in('A','B')}
   stats.append(dict(tokens=n,pairs=a.pairs,modes=values,effect_by_seed_block=effect(blocks)))
  for rank in(0,1):
   observed=(W/'profiles'/(rid+f'-rank{rank}.log')).read_text()
   if f'bulk_rdma_runtime_producer_poll microseconds={a.value}'not in observed:raise RuntimeError('Cadence was not applied on both ranks')
  report=dict(run=rid,bundle=a.bundle,native_commit=native,controller_commit=commit,poll_us=a.value,min_rows=a.min_rows,tiles=a.tiles,reverse=a.reverse,effective=verified,
   summary=stats,exact_tokens=True,full_logits_equal=True,
   limits='One native process, frozen code inputs, each seed warmed once, balanced opposite orders within seed. CI across seed blocks; confirm another independent window before retention. Both modes include the same private two-byte control at a prefill chunk boundary. Engine caches disabled; filesystem unpurged. Declared priming/warmups retained in raw data.')
  (W/'results'/(rid+'-summary.json')).write_text(json.dumps(report,indent=2))
 print(json.dumps(report),flush=True)

if __name__=='__main__':main()
