#!/usr/bin/env python3
"""Separate bounded mixed/C8/vision checks; no expensive short-client timing loop."""
import argparse,datetime,hashlib,json,os,shlex,subprocess,sys
from pathlib import Path
from dma_gain_trial import effective
from dma_research import SOURCE,identity,private_config
from research_window import Window,W


def control(relative,data):
 p=Path.home()/relative;fd=os.open(p,os.O_RDWR)
 try:
  if os.fstat(fd).st_size!=len(data)or os.pwrite(fd,data,0)!=len(data):raise RuntimeError('Private control write failed')
 finally:os.close(fd)
 program='import os;from pathlib import Path;f=os.open(Path.home()/'+repr(relative)+',os.O_RDWR);assert os.fstat(f).st_size=='+str(len(data))+';assert os.pwrite(f,'+repr(data)+',0)=='+str(len(data))+';os.close(f)'
 subprocess.run(['ssh','-o','BatchMode=yes','node0','python3 -c '+shlex.quote(program)],check=True,timeout=15)


def main():
 p=argparse.ArgumentParser();p.add_argument('--kind',choices=('tiles','poll'),required=True);p.add_argument('--value',type=int,required=True)
 p.add_argument('--bundle',required=True);p.add_argument('--checks',default='mixed,c8,vision');p.add_argument('--min-rows',type=int,choices=(0,2048),default=0);a=p.parse_args();commit=identity()
 if a.value not in((2,4)if a.kind=='tiles'else(10,25)):raise ValueError('Unsupported control')
 checks=a.checks.split(',')
 if not set(checks)<=set(('mixed','c8','vision')):raise ValueError('Known checks only')
 rid='dma-gain-followup-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+a.kind+str(a.value)
 relative='tfp/prefill-optimization/config/'+rid+'.flag';flag=Path.home()/relative;before=b'1'if a.kind=='tiles'else b'00';after=str(a.value).encode()if a.kind=='tiles'else f'{a.value:02}'.encode()
 with flag.open('xb')as f:f.write(before)
 flag.chmod(0o600);outputs={}
 with Window(rid)as window:
  recovery=json.loads(window.path.read_text())['recovery_config'];window.sample(rid);config=W/'config'/(rid+'.conf');text=private_config(recovery,a.bundle,rid,[])
  flags=(f'TF_COLL_BULK_PRODUCER_TILES=4 TF_DS_PREFILL_PRODUCER_TILES_FILE=$HOME/{relative}'if a.kind=='tiles'else f'TF_COLL_BULK_PRODUCER_TILES=1 TF_COLL_BULK_PRODUCER_POLL_US={a.value} TF_COLL_BULK_PRODUCER_POLL_MIN_ROWS={a.min_rows} TF_COLL_BULK_PRODUCER_POLL_FILE=$HOME/{relative}')
  for rank in(0,1):text+=f'WRAP{rank}="${{WRAP{rank}}} /usr/bin/env {flags}"\n'
  config.write_text(text);config.chmod(0o600);window.run(['scp','-q',str(flag),'node0:'+relative],'flag-copy',15);window.run(['scp','-q',str(config),'node0:tfp/prefill-optimization/config/'],'config-copy',15);window.start(config,rid)
  verified=effective(rid,{'TF_COLL_BULK':'rdma_dmabuf','TF_COLL_BULK_PRODUCER_TILES':'4'if a.kind=='tiles'else'1'})
  if'mixed'in checks:
   warm=W/'results'/(rid+'-warmup.json');program=('import json;from pathlib import Path;from prefill_bench import run;r=run("http://192.168.100.79:8181",json.loads(Path('+repr(str(W/'benchmarks/inputs/65536.json'))+').read_text()),'+repr(rid)+',max_tokens=64);r["warmup"]=True;Path('+repr(str(warm))+').write_text(json.dumps(r))')
   env=os.environ.copy();env['PYTHONPATH']=str(W/'scripts');window.run([sys.executable,'-c',program],'warmup65K',110,env=env,minimum=160)
   for label,data in(('A',before),('B',after)):
    control(relative,data);out=W/'results'/(rid+'-mixed-'+label+'.json');window.run([sys.executable,str(W/'scripts/mixed_check.py'),'--output',str(out)],'mixed-'+label,130,minimum=150);outputs[label]=json.loads(out.read_text())
  control(relative,after)
  for name,script,extra in(('c8','multi_prefill_check.py',[]),('vision','vision_check.py',['--boundary'])):
   if name not in checks:continue
   out=W/'results'/(rid+'-'+name+'.json');window.run([sys.executable,str(W/'scripts'/script),'--output',str(out),*extra],name,150,minimum=160 if name=='c8' else 45);outputs[name]=json.loads(out.read_text())
  window.stop(config,rid);log=W/'profiles'/(rid+'-rank0.log');window.run(['scp','-q',f'node0:tfp/prefill-optimization/runs/{rid}/rank0.log',str(log)],'rank0-log',15);(W/'profiles'/(rid+'-rank1.log')).write_bytes((W/'runs'/rid/'rank1.log').read_bytes())
  report=dict(run=rid,kind=a.kind,value=a.value,min_rows=a.min_rows,bundle=a.bundle,controller_commit=commit,native_commit=json.loads((W/'deploy'/a.bundle/'DEPLOY.json').read_text())['commit'],checks=checks,effective=verified,passed=all(r['passed']for r in outputs.values()))
  if'mixed'in checks:
   entries=[json.loads(l)for l in log.read_text().splitlines()if l.startswith('{"prompt_logits"')and json.loads(l)['rows']==65536]
   if len(entries)!=3 or len({e['sha256']for e in entries})!=1:raise RuntimeError('Full65K FP32 vocabulary logits changed')
   if outputs['A']['mixed_prefill']['token_ids_sha256']!=outputs['B']['mixed_prefill']['token_ids_sha256']:raise RuntimeError('Mixed prefill tokens changed')
   ratio=outputs['B']['mixed_decode']['max_event_gap_s']/outputs['A']['mixed_decode']['max_event_gap_s'];report.update(long_mixed_max_gap_ratio=ratio,full_logits_equal=True);report['passed']&=ratio<=1.05
  (W/'results'/(rid+'-summary.json')).write_text(json.dumps(report,indent=2))
 print(json.dumps(report),flush=True)
if __name__=='__main__':main()
