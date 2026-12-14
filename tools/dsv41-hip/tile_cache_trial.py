#!/usr/bin/env python3
"""Exact prefix/ZIP boundary and private persistent restart checks for producer regions."""
import argparse,datetime,hashlib,json,os,sys,time
from pathlib import Path
from dma_gain_trial import effective
from dma_research import SOURCE,identity,private_config
from helper_trial import set_mode
from research_window import Window,W


def main():
 p=argparse.ArgumentParser();p.add_argument('--tiles',type=int,choices=(2,4),required=True)
 p.add_argument('--bundle',default='dma-producer-tiles-v2');a=p.parse_args();commit=identity()
 rid='dma-tile-cache-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+f'-tiles{a.tiles}'
 relative='tfp/prefill-optimization/config/'+rid+'.flag';flag=Path.home()/relative
 with flag.open('xb')as f:f.write(b'1')
 flag.chmod(0o600);all_rows=[];exact={};hashes={};cache_root='tfp/prefill-optimization/private-cache/'+rid
 with Window(rid)as window:
  recovery=json.loads(window.path.read_text())['recovery_config'];window.sample(rid)
  window.run(['scp','-q',str(flag),'node0:'+relative],'control-copy',15)
  def config_for(stage,cache):
   config=W/'config'/(rid+'-'+stage+'.conf');text=private_config(recovery,a.bundle,rid,[])
   if cache:text+='PROMPT_CACHE_GIB=0.125\nPROMPT_DISK_GIB=2\n'
   for rank in(0,1):text+=f'WRAP{rank}="${{WRAP{rank}}} /usr/bin/env TF_COLL_BULK_PRODUCER_TILES=4 TF_DS_PREFILL_PRODUCER_TILES_FILE=$HOME/{relative} TF_DS_PROMPT_DISK_QUEUE_MIB=64"\n'
   config.write_text(text);config.chmod(0o600)
   window.run(['scp','-q',str(config),'node0:tfp/prefill-optimization/config/'],'copy-'+stage,15)
   return config
  def request(n,tiles,stage):
   set_mode(relative,tiles);out=W/'results'/f'{rid}-{len(all_rows):03}-{stage}-{n}.json'
   program=('import json;from pathlib import Path;from prefill_bench import run;'
    'ids=json.loads(Path('+repr(str(W/'benchmarks/inputs/16384.json'))+').read_text())[:'+str(n)+'];'
    'r=run("http://192.168.100.79:8181",ids,'+repr(rid)+',max_tokens=16);Path('+repr(str(out))+').write_text(json.dumps(r))')
   env=os.environ.copy();env['PYTHONPATH']=str(W/'scripts')
   window.run([sys.executable,'-c',program],f'request-{len(all_rows):03}',75,env=env,minimum=100)
   row=json.loads(out.read_text());row.update(stage=stage,tiles=tiles,controller_commit=commit)
   out.write_text(json.dumps(row,indent=2));all_rows.append(row)
   if n in exact and exact[n]!=row['token_ids_sha256']:raise RuntimeError('Boundary/cache generated tokens changed')
   exact[n]=row['token_ids_sha256']
   return row
  def collect(stage,start):
   run=rid+'-'+stage
   window.run(['scp','-q',f'node0:tfp/prefill-optimization/runs/{run}/rank0.log',str(W/'profiles'/(run+'-rank0.log'))],'log-'+stage,15)
   (W/'profiles'/(run+'-rank1.log')).write_bytes((W/'runs'/run/'rank1.log').read_bytes())
   entries=[json.loads(l)for l in(W/'profiles'/(run+'-rank0.log')).read_text().splitlines()if l.startswith('{"prompt_logits"')and json.loads(l)['rows']!=42]
   rows=all_rows[start:]
   if len(entries)!=len(rows):raise RuntimeError('Incomplete boundary/cache full-logit sequence')
   for entry,row in zip(entries,rows):
    n=row['prompt_tokens']
    if entry['rows']!=n:raise RuntimeError('Boundary/cache logit row mismatch')
    if n in hashes and hashes[n]!=entry['sha256']:raise RuntimeError('Boundary/cache full FP32 vocabulary logits changed')
    hashes[n]=entry['sha256']
  base=config_for('uncached',False);window.start(base,rid+'-uncached')
  effective(rid+'-uncached',{'TF_COLL_BULK':'rdma_dmabuf','TF_COLL_BULK_PRODUCER_TILES':'4'})
  for n in(2047,2048,2049,4095,4096,4097,8191,8192,8193,12288,16384):
   for tiles in(1,a.tiles):
    r=request(n,tiles,'uncached')
    if r['cached_tokens']!=0:raise RuntimeError('Unexpected engine cache hit in reference')
  window.stop(base,rid+'-uncached');collect('uncached',0)
  set_mode(relative,a.tiles);cache=config_for('prefix',True);at=len(all_rows);window.start(cache,rid+'-prefix')
  prefix={n:request(n,a.tiles,'prefix')for n in(8192,12288,16384)}
  if not all(prefix[n]['cached_tokens']>0 for n in(12288,16384)):raise RuntimeError('Private prefix extension did not hit')
  # Only our private writer is allowed to drain; original cache directories are never opened.
  time.sleep(3);window.stop(cache,rid+'-prefix');collect('prefix',at)
  at=len(all_rows);window.start(cache,rid+'-resume');resume=request(16384,a.tiles,'resume')
  if resume['cached_tokens']<=0:raise RuntimeError('Private restart did not resume a persistent prefix')
  window.stop(cache,rid+'-resume');collect('resume',at)
  report=dict(run=rid,bundle=a.bundle,tiles=a.tiles,controller_commit=commit,native_commit=json.loads((W/'deploy'/a.bundle/'DEPLOY.json').read_text())['commit'],
   passed=True,exact_tokens=True,full_logits_equal=True,prefix_cached_tokens={n:r['cached_tokens']for n,r in prefix.items()},restart_cached_tokens=resume['cached_tokens'],
   private_cache_root=cache_root,max_explicit_auxiliary_mib=192,records=all_rows,
   limits='Original cache roots protected. Private128MiB retained-state budget plus64MiB writer queue; fresh namespace on both ranks. Same-build cache compatibility across producer controls, not historical deployment namespace reuse. No speed claim from cached tokens.')
  (W/'results'/(rid+'-summary.json')).write_text(json.dumps(report,indent=2))
 print(json.dumps({k:v for k,v in report.items()if k!='records'}),flush=True)

if __name__=='__main__':main()
