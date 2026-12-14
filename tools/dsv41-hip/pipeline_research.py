#!/usr/bin/env python3
"""Build or profile immutable private bundles in guarded20-minute windows."""
import argparse
import datetime
import json
import hashlib
import os
import re
from pathlib import Path
import shlex
import subprocess
import sys
import time
from research_window import Window,W
sys.path.insert(0,str(W/'scripts'))
from calibrate_clocks import calibrate


def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=('build','timeline','counters','control','reference'));p.add_argument('--label',default='research-v1');p.add_argument('--kernel',default='tf_ds_exl3_pf_experts_gu64_k6');p.add_argument('--size',type=int,choices=(32768,65536,131072),default=32768);p.add_argument('--sweep-base',help='Immutable baseline bundle for full in-place transport sweep before build');p.add_argument('--numeric-sizes',help='Comma separated 32768,65536,131072');p.add_argument('--numeric-only',action='store_true');p.add_argument('--bulk-gates',action='store_true');p.add_argument('--inline-reference',action='store_true',help='Before worker control, measure same-build inline direct baseline');p.add_argument('--producer-poll-us',type=int,choices=(0,10,25,50),default=0);p.add_argument('--schedule',choices=('round_robin','oldest_first'),default='round_robin');p.add_argument('--inflight',type=int,choices=(1,2),default=1);p.add_argument('--signal-every',type=int,choices=(1,4,8),default=1);p.add_argument('--bulk-progress',choices=('inline','worker'),default='inline');p.add_argument('--bulk-mode',choices=('legacy','rdma_dma','rdma_dmabuf'),default='legacy');p.add_argument('--chunk-mib',type=int,choices=(2,4,8),default=4);p.add_argument('--window',type=int,choices=(2,4,8),default=4);a=p.parse_args()
 sizes=[int(n)for n in a.numeric_sizes.split(',')]if a.numeric_sizes else[a.size]
 if not sizes or any(n not in(32768,65536,131072)for n in sizes) or len(set(sizes))!=len(sizes):raise ValueError('Invalid numeric sizes')
 if not re.fullmatch(r'[A-Za-z0-9_-]+',a.label) or not re.fullmatch(r'[A-Za-z0-9_]+',a.kernel):raise ValueError('Use literal label/kernel names')
 stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ');rid='research-'+stamp+'-'+a.phase
 source=W/'worktree'
 commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()
 if subprocess.check_output(['git','status','--porcelain'],cwd=source,text=True).strip():raise RuntimeError('Commit source before research runs')
 dest=W/'deploy'/a.label
 if a.inline_reference and(a.phase!='control'or a.bulk_mode!='rdma_dmabuf'or a.bulk_progress!='worker'or a.inflight!=1):raise ValueError('Inline reference requires direct single-worker control')
 if a.sweep_base and (a.phase!='build' or not re.fullmatch(r'[A-Za-z0-9_-]+',a.sweep_base)):raise ValueError('Sweep base requires build and a literal bundle')
 if a.phase=='build'and dest.exists():raise RuntimeError('Preserve existing immutable bundle; choose another label')
 if a.phase!='build':assert dest.is_dir(),'Build immutable bundle first'
 with Window(rid)as window:
  if a.phase=='build':
   if a.sweep_base:
    measurements=[]
    for mode in('legacy','rdma_dma','rdma_dmabuf'):
     settings=[(4,4)]if mode=='legacy'else[(ch,depth)for ch in(2,4,8)for depth in(2,4,8)]
     for ch,depth in settings:
      prefix=W/'results'/f'{rid}-sweep-{mode}-c{ch}-w{depth}-inplace'
      command=[sys.executable,str(source/'tools/dsv41-hip/bulk_research.py'),'collective-pair','--bundle',a.sweep_base,'--modes',mode,'--chunk-mib',str(ch),'--window',str(depth),'--reps','50','--warmups','5','--inplace','--prefix',str(prefix)]
      window.run(command,f'sweep-{mode}-c{ch}-w{depth}',150,W,minimum=480)
      measurements.append(dict(mode=mode,chunk_mib=ch,window=depth,inplace=True,prefix=str(prefix)))
    identity=json.loads((W/'deploy'/a.sweep_base/'DEPLOY.json').read_text())
    (W/'results'/(rid+'-identity.json')).write_text(json.dumps(dict(bundle=identity,measurements=measurements),indent=2))
   env=os.environ.copy();env.update(TF_RDMA_TEST_DEVICE='rocep195s0',TF_RDMA_GID_INDEX='3')
   cmd=['bash','-c','source "$HOME/tfp/env.sh"; exec tools/dsv41-hip/zig_build.sh test test-dsv41-hip-host native-hip dsv41-hip-coll-build -Dhip-arch=gfx1151 -Drocm="$ROCM_PATH" -Dhipcc="$ROCM_PATH/bin/hipcc" -Dhip-include="$ROCM_PATH/include" -Dhip-device-lib="$ROCM_PATH/lib/llvm/amdgcn/bitcode" -Dhip-triton-kit="$HOME/tfp/tri/kit/gfx1151" --summary all']
   window.run(cmd,'build',timeout=720,cwd=source,env=env,minimum=300)
   driver='from compute_trial import bundle;bundle(__import__("sys").argv[1],__import__("sys").argv[2])'
   env['PYTHONPATH']=str(W/'scripts')
   window.run([sys.executable,'-c',driver,a.label,commit],'bundle',60,W,env)
   if a.bulk_gates:
    for mode in ('rdma_dma','rdma_dmabuf'):
     prefix=W/'results'/(rid+'-'+mode+'-isolated')
     command=[sys.executable,str(source/'tools/dsv41-hip/bulk_research.py'),'collective-pair','--bundle',a.label,'--modes',mode,'--bulk-progress',a.bulk_progress if mode=='rdma_dmabuf' else 'inline','--producer-poll-us',str(a.producer_poll_us if mode=='rdma_dmabuf' and a.bulk_progress=='worker' else 0),'--inflight',str(a.inflight if mode=='rdma_dmabuf' else 1),'--schedule',a.schedule if mode=='rdma_dmabuf' and a.inflight==2 else 'round_robin','--signal-every',str(a.signal_every),'--reps','20','--prefix',str(prefix)]
     window.run(command,'bulk-micro-'+mode,150,W,minimum=300)
     for fault in ('kill','stall','site','abort','close')+ (('ticket_site',)if mode=='rdma_dmabuf'and a.inflight==2 else()):
      command=[sys.executable,str(source/'tools/dsv41-hip/bulk_research.py'),'collective-pair','--bundle',a.label,'--modes',mode,'--bulk-progress',a.bulk_progress if mode=='rdma_dmabuf' else 'inline','--producer-poll-us',str(a.producer_poll_us if mode=='rdma_dmabuf' and a.bulk_progress=='worker' else 0),'--inflight',str(a.inflight if mode=='rdma_dmabuf' else 1),'--schedule',a.schedule if mode=='rdma_dmabuf' and a.inflight==2 else 'round_robin','--signal-every',str(a.signal_every),'--reps','1','--prefix',str(W/'results'/(rid+'-'+mode+'-fault-'+fault)),'--fault',fault]
      window.run(command,'bulk-fault-'+mode+'-'+fault,150,W,minimum=180)
  base=(W/'config/slots-4352.conf').read_text()+"\nDEPLOY_DIR='$HOME/tfp/prefill-optimization/deploy/"+a.label+"'\nCOLL_STATS=1\nLOGITS_SHA=1\n"
  trace=a.phase=='timeline'
  profile=a.phase in('timeline','counters')
  for rank,home in ((0,'/home/vivian'),(1,'/home/andromeda')):
   env=f'/usr/bin/env TF_COLL_BULK={a.bulk_mode} TF_COLL_BULK_PROGRESS={a.bulk_progress if a.bulk_mode=="rdma_dmabuf" else "inline"} TF_COLL_BULK_PRODUCER_POLL_US={a.producer_poll_us if a.bulk_mode=="rdma_dmabuf"and a.bulk_progress=="worker"else 0} TF_COLL_BULK_INFLIGHT={a.inflight if a.bulk_mode=="rdma_dmabuf" else 1} TF_COLL_BULK_SCHED={a.schedule if a.bulk_mode=="rdma_dmabuf" and a.inflight==2 else "round_robin"} TF_COLL_BULK_SIGNAL_EVERY={a.signal_every if a.bulk_mode!="legacy" else 1} TF_COLL_BULK_CHUNK_MIB={a.chunk_mib} TF_COLL_BULK_WINDOW={a.window} TF_DS_PREFILL_TRACE={int(trace)} TF_DS_PREFILL_TRACE_FILE={home}/tfp/prefill-optimization/profiles/{rid}-rank{rank}.bin TF_DS_PREFILL_IO_STATS={int(profile)}'
   if profile:
    counters=f'--pmc OccupancyPercent L2CacheHit MemUnitBusy --kernel-include-regex {a.kernel}'if a.phase=='counters'else''
    env+=f' /opt/rocm/10.1.0/bin/rocprofv3 --kernel-trace --memory-copy-trace --stats {counters} --output-format csv -d {home}/tfp/prefill-optimization/profiles/{rid}/rank{rank} --'
   if rank==0:env+=' /home/vivian/tfp/bin/enable-dashboard.sh'
   base+=f'\nWRAP{rank}="{env}"\n'
  config=W/'config'/(rid+'.conf');config.write_text(base)
  window.run(['scp','-q',str(config),'node0:tfp/prefill-optimization/config/'],'config-copy',30,W)
  if window.remaining()<180:raise TimeoutError('Build complete; not enough budget to load private model safely')
  window.sample(rid)
  extra_paths=[]
  if a.inline_reference:
   ref_run=rid+'-inline-reference';ref_config=W/'config'/(ref_run+'.conf')
   ref_config.write_text(base.replace('TF_COLL_BULK_PROGRESS=worker','TF_COLL_BULK_PROGRESS=inline').replace('TF_COLL_BULK_PRODUCER_POLL_US='+str(a.producer_poll_us),'TF_COLL_BULK_PRODUCER_POLL_US=0'))
   window.run(['scp','-q',str(ref_config),'node0:tfp/prefill-optimization/config/'],'inline-config-copy',30,W)
   window.start(ref_config,ref_run)
   ref_out=W/'results'/(rid+'-inline-reference.jsonl');extra_paths.append(ref_out)
   window.run([sys.executable,str(W/'scripts/prefill_bench.py'),'--url','http://192.168.100.79:8181','--inputs',str(W/'benchmarks/inputs'),'--sizes',','.join(map(str,sizes)),'--reps','4','--max-tokens','64','--label',a.label+'-inline-reference','--output',str(ref_out)],'inline-reference-measure',360,W,minimum=450)
   window.stop(ref_config,ref_run)
   window.run(['scp','-q',f'node0:tfp/prefill-optimization/runs/{ref_run}/rank0.log',str(W/'profiles'/(ref_run+'-rank0.log'))],'inline-rank0-log',30,W)
   (W/'profiles'/(ref_run+'-rank1.log')).write_bytes((W/'runs'/ref_run/'rank1.log').read_bytes())
  window.start(config,rid)
  clock=calibrate();(W/'profiles'/(rid+'-clock.json')).write_text(json.dumps(clock,indent=2))
  tests=[('numeric'+(str(n)if a.numeric_sizes else''),n,W/'benchmarks/inputs',64)for n in sizes]
  if a.phase=='timeline' and not a.numeric_only:tests.append(('broad',93335,W/'benchmarks/spark-method',1))
  result_paths=list(extra_paths)
  for case,n,inputs,budget in tests:
   out=W/'results'/(rid+'-'+case+'.jsonl');result_paths.append(out)
   command=[sys.executable,str(W/'scripts/prefill_bench.py'),'--url','http://192.168.100.79:8181','--inputs',str(inputs),'--sizes',str(n),'--reps',str(3 if a.phase in('control','reference')else 1),'--max-tokens',str(budget),'--label',a.label+'-'+a.phase+'-'+case,'--output',str(out)]
   window.run(command,'measure-'+case,timeout=420,cwd=W,minimum=120)
  (W/'profiles'/(rid+'-clock-end.json')).write_text(json.dumps(calibrate(),indent=2))
  if trace:
   (W/'profiles'/(rid+'-trace-cutoff.json')).write_text(json.dumps({'local_monotonic_ns':time.monotonic_ns()}))
   env=os.environ.copy();env['PYTHONPATH']=str(W/'scripts')
   probe="import json;from prefill_bench import run;from pathlib import Path;print(json.dumps(run('http://192.168.100.79:8181',json.loads((Path.home()/'tfp/prefill-optimization/benchmarks/inputs/4096.json').read_text())[:128],'trace-flush',max_tokens=1)))"
   window.run([sys.executable,'-c',probe],'trace-flush',30,W,env)
  if a.phase=='control':
   cases='health,probe,repeat,stream_equal,short,system_multi,tools,json,thinking,stop,max_tokens,seeded,concurrent,cancel,replay_boundary,drafts,drafts_budget,drafts_eos,drafts_cancel,drafts_accounting'
   window.run([sys.executable,str(source/'tools/dsv41-hip/qual/serve_qual.py'),'http://192.168.100.79:8181',str(W/'results'/(rid+'-qual.json')),'--model','DeepSeek V4.1 Flash','--context','1046510','--drafts','1','--long','1','--cases',cases],'qual',240,W,minimum=180)
   for script,extra in (('mixed_check.py',[]),('multi_prefill_check.py',[]),('vision_check.py',['--boundary']),('boundary_check.py',['--reference',str(W/'results/extended-20261204T053057Z-traffic-baseline-boundary.json')])):
    name=script.removesuffix('.py')
    minimum=120 if script in('vision_check.py','boundary_check.py')else 180
    window.run([sys.executable,str(W/'scripts'/script),'--output',str(W/'results'/(rid+'-'+name+'.json')),*extra],name,240,W,minimum=minimum)
  if profile:window.run([sys.executable,str(source/'tools/dsv41-hip/profile_stop.py'),rid],'profiler-finalize',30,W)
  window.stop(config,rid)
  window.run(['scp','-q',f'node0:tfp/prefill-optimization/runs/{rid}/rank0.log',str(W/'profiles'/(rid+'-rank0.log'))],'rank0-log',30,W)
  (W/'profiles'/(rid+'-rank1.log')).write_bytes((W/'runs'/rid/'rank1.log').read_bytes())
  if profile:
   (W/'profiles'/rid).mkdir(exist_ok=True)
   window.run(['scp','-qr',f'node0:tfp/prefill-optimization/profiles/{rid}/rank0',str(W/'profiles'/rid)+'/'],'gpu-trace-copy',60,W)
   for rank in(0,1):
    if not list((W/'profiles'/rid/f'rank{rank}').rglob('*kernel_trace.csv')):raise RuntimeError(f'Missing finalized rank{rank} GPU trace')
  if trace:window.run(['scp','-q',f'node0:tfp/prefill-optimization/profiles/{rid}-rank0.bin',str(W/'profiles'/(rid+'-rank0.bin'))],'host-trace-copy',30,W)
  for out in result_paths:
   is_inline=out.name.endswith('-inline-reference.jsonl')
   rows=[json.loads(l)for l in out.read_text().splitlines()]
   for r in rows:r['resource_run']=rid;r['source_commit']=json.loads((dest/'DEPLOY.json').read_text())['commit'];r['diagnostic']=profile;r['bulk_mode']=a.bulk_mode;r['bulk_progress']='inline'if is_inline else a.bulk_progress if a.bulk_mode=='rdma_dmabuf'else'inline';r['warmup']=is_inline and r['repetition']==0;r['inflight']=a.inflight if a.bulk_mode=='rdma_dmabuf'else 1;r['schedule']=a.schedule if a.bulk_mode=='rdma_dmabuf'and a.inflight==2 else'round_robin';r['signal_every']=a.signal_every if a.bulk_mode!='legacy'else 1;r['producer_poll_us']=0 if is_inline else a.producer_poll_us if a.bulk_mode=='rdma_dmabuf'and a.bulk_progress=='worker'else 0;r['config_sha256']=hashlib.sha256((ref_config if is_inline else config).read_bytes()).hexdigest()
   out.write_text(''.join(json.dumps(r)+'\n'for r in rows))
 print(json.dumps({'run':rid,'phase':a.phase,'bundle':a.label,'results':[str(x)for x in result_paths]}),flush=True)

if __name__=='__main__':main()
