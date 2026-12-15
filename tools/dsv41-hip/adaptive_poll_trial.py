#!/usr/bin/env python3
"""Qualify adaptive large-chunk producer sleeping against busy polling in the same process."""
import argparse,datetime,hashlib,json,math,os,statistics,sys
from pathlib import Path
from dma_gain_trial import effective
from dma_research import SOURCE,identity,private_config
from poll_client import set_poll
from research_window import Window,W


def p95(v):return sorted(v)[math.ceil(.95*len(v))-1]


def main():
 p=argparse.ArgumentParser();p.add_argument('--value',type=int,choices=(10,25),required=True)
 p.add_argument('--cases',type=int,choices=(6,12,24),default=12);p.add_argument('--bundle',default='dma-adaptive-cadence-v1')
 p.add_argument('--min-rows',type=int,choices=(0,2048),default=2048);p.add_argument('--tiles',type=int,choices=(1,2,4),default=1)
 p.add_argument('--extended',action='store_true');a=p.parse_args();commit=identity()
 gates=[json.loads(p.read_text())for p in(W/'results').glob('dma-tile-gates-*-summary.json')]
 if not any(g['bundle']==a.bundle and g.get('partial_failures_passed')for g in gates):raise RuntimeError('Require current native protocol gates')
 rid='dma-adaptive-poll-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+f'-poll{a.value}-min{a.min_rows}-tiles{a.tiles}'
 relative='tfp/prefill-optimization/config/'+rid+'.flag';flag=Path.home()/relative
 with flag.open('xb')as out:out.write(b'00')
 flag.chmod(0o600);native=json.loads((W/'deploy'/a.bundle/'DEPLOY.json').read_text())['commit']
 with Window(rid)as window:
  recovery=json.loads(window.path.read_text())['recovery_config'];window.sample(rid)
  config=W/'config'/(rid+'.conf');text=private_config(recovery,a.bundle,rid,[])
  for rank in(0,1):text+=f'WRAP{rank}="${{WRAP{rank}}} /usr/bin/env TF_COLL_BULK_PRODUCER_TILES={a.tiles} TF_COLL_BULK_PRODUCER_POLL_US={a.value} TF_COLL_BULK_PRODUCER_POLL_MIN_ROWS={a.min_rows} TF_COLL_BULK_PRODUCER_POLL_FILE=$HOME/{relative}"\n'
  config.write_text(text);config.chmod(0o600)
  window.run(['scp','-q',str(flag),'node0:'+relative],'control-copy',15)
  window.run(['scp','-q',str(config),'node0:tfp/prefill-optimization/config/'],'config-copy',15)
  window.start(config,rid)
  verified=effective(rid,{'TF_COLL_BULK':'rdma_dmabuf','TF_COLL_BULK_PRODUCER_TILES':str(a.tiles),'TF_COLL_BULK_PRODUCER_POLL_US':str(a.value),'TF_COLL_BULK_PRODUCER_POLL_MIN_ROWS':str(a.min_rows)})
  raw=W/'results'/(rid+'-client.jsonl')
  window.run([sys.executable,str(SOURCE/'tools/dsv41-hip/poll_client.py'),'--label',rid,'--control-relative',relative,
   '--value',str(a.value),'--cases',str(a.cases),'--output',str(raw)],'interleaved-shared-and-solo',600,minimum=250)
  records=json.loads(raw.with_suffix('.records.json').read_text())
  for index,row in enumerate(records):
   row.update(poll_min_rows=a.min_rows,tiles=a.tiles,controller_commit=commit,native_commit=native,bundle=a.bundle,config_sha256=hashlib.sha256(config.read_bytes()).hexdigest())
   (W/'results'/f'{rid}-request-{index:03}.json').write_text(json.dumps(row,indent=2))
  mixed={}
  if a.extended:
   # Declare the common65K lookup warmup before comparing service gaps; its raw result is retained.
   set_poll(relative,0);warm=W/'results'/(rid+'-mixed-warmup.json')
   program=('import json;from pathlib import Path;from prefill_bench import run;r=run("http://192.168.100.79:8181",json.loads(Path('+repr(str(W/'benchmarks/inputs/65536.json'))+').read_text()),'+repr(rid)+',max_tokens=64);r["warmup"]=True;Path('+repr(str(warm))+').write_text(json.dumps(r))')
   env=os.environ.copy();env['PYTHONPATH']=str(W/'scripts')
   window.run([sys.executable,'-c',program],'common65K-warmup',110,env=env,minimum=200)
   for value in(0,a.value):
    set_poll(relative,value);out=W/'results'/(rid+f'-mixed-{value}.json')
    window.run([sys.executable,str(W/'scripts/mixed_check.py'),'--output',str(out)],f'mixed-{value}',130,minimum=160)
    mixed[value]=json.loads(out.read_text())
   for script,extra in(('multi_prefill_check.py',[]),('vision_check.py',['--boundary'])):
    out=W/'results'/(rid+'-'+script.removesuffix('.py')+'.json')
    window.run([sys.executable,str(W/'scripts'/script),'--output',str(out),*extra],script,150,minimum=180)
  set_poll(relative,0);window.stop(config,rid)
  window.run(['scp','-q',f'node0:tfp/prefill-optimization/runs/{rid}/rank0.log',str(W/'profiles'/(rid+'-rank0.log'))],'rank0-log',15)
  (W/'profiles'/(rid+'-rank1.log')).write_bytes((W/'runs'/rid/'rank1.log').read_bytes())
  text=(W/'profiles'/(rid+'-rank0.log')).read_text()
  entries=[json.loads(l)for l in text.splitlines()if l.startswith('{"prompt_logits"')and json.loads(l)['rows']in{512,4096}]
  if not entries or entries[0]['rows']!=512:raise RuntimeError('Missing background-start logits')
  entries=entries[1:1+len(records)]
  if len(entries)!=len(records):raise RuntimeError('Incomplete exact logit sequence')
  hashes={}
  for e,r in zip(entries,records):
   if e['rows']!=r['prompt_tokens']:raise RuntimeError('Full-logit row sequence mismatch')
   key=(r['stage'],r['prompt_tokens'],r['case'])
   if key in hashes and hashes[key]!=e['sha256']:raise RuntimeError('Full vocabulary logits changed')
   hashes[key]=e['sha256']
  for rank in(0,1):
   log=(W/'profiles'/(rid+f'-rank{rank}.log')).read_text()
   if f'bulk_rdma_runtime_producer_poll microseconds={a.value}'not in log:raise RuntimeError('Native did not apply cadence on both ranks')
  shorts=[]
  for size in(512,4096):
   cells={m:[r for r in records if r['stage']=='shared_short'and not r['warmup']and r['prompt_tokens']==size and r['mode']==m]for m in('A','B')}
   values={m:dict(median=statistics.median(r['ttft_seconds']for r in rs),p95=p95([r['ttft_seconds']for r in rs]),
    max_background_gap=max(r['background_max_gap_seconds']for r in rs))for m,rs in cells.items()}
   shorts.append(dict(tokens=size,modes=values,p95_ratio=values['B']['p95']/values['A']['p95'],max_gap_ratio=values['B']['max_background_gap']/values['A']['max_background_gap']))
  solo={m:[r['solo_decode_tps']for r in records if r['stage']=='solo_decode'and r['mode']==m]for m in('A','B')}
  solo_ratio=statistics.median(solo['B'])/statistics.median(solo['A'])
  report=dict(run=rid,bundle=a.bundle,native_commit=native,controller_commit=commit,effective=verified,poll_us=a.value,min_rows=a.min_rows,tiles=a.tiles,cases=a.cases,
   short=shorts,solo_decode_ratio=solo_ratio,full_logits_equal=True,exact_generated_tokens=True,
   screen_passed=all(r['p95_ratio']<=1.02 and r['max_gap_ratio']<=1.05 for r in shorts)and solo_ratio>=.98,
   limits='Same native processes, balanced paired controls, explicit per-input lookup warmups retained. Engine KV/disk caches disabled; filesystem unpurged. Warm-prefix latency qualification, not first-look storage performance. Requested cadence is filtered by native chunk rows: below min_rows the effective poll is0 for both controls. No production promotion.')
  if mixed:
   report['long_mixed_max_gap_ratio']=mixed[a.value]['mixed_decode']['max_event_gap_s']/mixed[0]['mixed_decode']['max_event_gap_s']
   report['screen_passed']=report['screen_passed']and report['long_mixed_max_gap_ratio']<=1.05 and all(r['passed']for r in mixed.values())
  (W/'results'/(rid+'-summary.json')).write_text(json.dumps(report,indent=2))
 print(json.dumps(report),flush=True)

if __name__=='__main__':main()
