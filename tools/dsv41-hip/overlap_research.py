#!/usr/bin/env python3
"""One two-block half of ABBA, one warmup plus three measured requests per context/process."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0,str(Path.home()/'tfp/prefill-optimization/worktree/tools/dsv41-hip'))
from research_window import Window,W

PRESETS={
 'legacy':('legacy','inline',1),
 'direct_inline':('rdma_dmabuf','inline',1),
 'direct_worker':('rdma_dmabuf','worker',1),
 'direct_two':('rdma_dmabuf','worker',2),
 'direct_two_paced':('rdma_dmabuf','worker',2),
}

def main():
 p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--a',choices=PRESETS,default='legacy');p.add_argument('--b',choices=PRESETS,default='direct_worker');p.add_argument('--order',choices=('AB','BA'),required=True);p.add_argument('--chunk-mib',type=int,choices=(2,4,8),default=4);p.add_argument('--window',type=int,choices=(2,4,8),default=4);p.add_argument('--producer-poll-us',type=int,choices=(0,10,25,50),default=0);p.add_argument('--schedule',choices=('round_robin','oldest_first'),default='round_robin');p.add_argument('--signal-every',type=int,choices=(1,4,8),default=1);p.add_argument('--sizes',default='32768,65536');a=p.parse_args()
 if 'direct_two_paced'in(a.a,a.b)and a.producer_poll_us==0:raise ValueError('Paced preset needs nonzero producer poll interval')
 if not re.fullmatch('[A-Za-z0-9_-]+',a.bundle):raise ValueError('Literal bundle name only')
 sizes=[int(x)for x in a.sizes.split(',')]
 if any(x not in(32768,65536)for x in sizes):raise ValueError('Unsupported sizes')
 if sum(sizes)*4/1400*2>620:raise ValueError('Split larger benchmarks across guarded windows')
 stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ');rid='overlap-'+stamp+'-'+a.order.lower()
 identity=json.loads((W/'deploy'/a.bundle/'DEPLOY.json').read_text())
 expected={r['rows']:r['sha256']for r in json.loads((W/'results/bulk-v4-full-logit-equality.json').read_text())['checks']['direct-measure']if r['rows']in sizes}
 hashes={};blocks=[]
 with Window(rid)as window:
  window.sample(rid)
  for i,key in enumerate(a.order):
   preset=a.a if key=='A'else a.b;mode,progress,inflight=PRESETS[preset];poll=a.producer_poll_us if preset=='direct_two_paced'else 0
   run=rid+'-'+str(i)+'-'+preset
   base=(W/'config/slots-4352.conf').read_text()+f"\nDEPLOY_DIR='$HOME/tfp/prefill-optimization/deploy/{a.bundle}'\nCOLL_STATS=1\nLOGITS_SHA=1\n"
   for rank in(0,1):
    wrap=f'/usr/bin/env TF_COLL_BULK={mode} TF_COLL_BULK_PROGRESS={progress} TF_COLL_BULK_INFLIGHT={inflight} TF_COLL_BULK_PRODUCER_POLL_US={poll} TF_COLL_BULK_SCHED={a.schedule if inflight==2 else "round_robin"} TF_COLL_BULK_SIGNAL_EVERY={a.signal_every if mode!="legacy"else 1} TF_COLL_BULK_CHUNK_MIB={a.chunk_mib} TF_COLL_BULK_WINDOW={a.window}'
    if rank==0:wrap+=' /home/vivian/tfp/bin/enable-dashboard.sh'
    base+=f'\nWRAP{rank}="{wrap}"\n'
   config=W/'config'/(run+'.conf');config.write_text(base)
   window.run(['scp','-q',str(config),'node0:tfp/prefill-optimization/config/'],'copy-'+preset,30,W)
   window.start(config,run)
   out=W/'results'/(run+'.jsonl')
   window.run([sys.executable,str(W/'scripts/prefill_bench.py'),'--url','http://192.168.100.79:8181','--inputs',str(W/'benchmarks/inputs'),'--sizes',a.sizes,'--reps','4','--max-tokens','64','--label',preset,'--output',str(out)],'measure-'+preset,timeout=360,cwd=W,minimum=180)
   window.stop(config,run)
   window.run(['scp','-q',f'node0:tfp/prefill-optimization/runs/{run}/rank0.log',str(W/'profiles'/(run+'-rank0.log'))],'log-'+preset,30,W)
   (W/'profiles'/(run+'-rank1.log')).write_bytes((W/'runs'/run/'rank1.log').read_bytes())
   full=[]
   for rank in(0,1):
    entries=[json.loads(line)for line in(W/'profiles'/(run+f'-rank{rank}.log')).read_text().splitlines()if line.startswith('{"prompt_logits"')]
    # Only rank0 constructs/emits the final vocabulary logits in this TP2 server.
    if rank==1:
     if entries:raise AssertionError('Unexpected rank1 full logits; inspect engine ownership')
     continue
    for size in sizes:
     check=[e for e in entries if e['rows']==size]
     if len(check)!=4 or any(e['sha256']!=expected.get(size,check[0]['sha256'])for e in check):raise AssertionError((preset,rank,size,check))
     full+=check
   rows=[json.loads(x)for x in out.read_text().splitlines()]
   for row in rows:
    n=row['prompt_tokens'];value=(row['input_sha256'],row['token_ids_sha256'])
    if n in hashes and hashes[n]!=value:raise AssertionError('Generated tokens changed')
    hashes[n]=value
    if row['cached_tokens']!=0:raise AssertionError('Cached prompt')
    row.update(warmup=row['repetition']==0,preset=preset,source_commit=identity['commit'],resource_run=rid,bundle=a.bundle,config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),bulk_progress=progress,inflight=inflight,producer_poll_us=poll,schedule=a.schedule if inflight==2 else "round_robin",signal_every=a.signal_every if mode!="legacy"else 1,chunk_mib=a.chunk_mib,window=a.window,diagnostic=False)
   out.write_text(''.join(json.dumps(row)+'\n'for row in rows))
   blocks.append(dict(preset=preset,run=run,results=str(out),full_logits=full))
  (W/'results'/(rid+'-identity.json')).write_text(json.dumps(dict(bundle=identity,order=a.order,a=a.a,b=a.b,blocks=blocks),indent=2))
 print(json.dumps(dict(run=rid,restored=True)),flush=True)

if __name__=='__main__':main()
