#!/usr/bin/env python3
"""Paired read-only lookup replays under a deadline and recorded cache history."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import time
from research_window import Window, W

REMOTE_PROGRAM = r'''
import json,os,subprocess,sys,time
from pathlib import Path
spec=json.loads(sys.stdin.read())
root=Path.home()/'tfp/prefill-optimization'
job=spec['job'];table=job['table'];command=[str(root/'experiments/research-next/engram_io_microbench')]
for name in ('weight','scale'):
 t=table[name];file=str(Path.home()/'models'/Path(t['file']).relative_to('/home/andromeda/models'))
 command.extend([file,str(t['offset']),str(t['width'])])
command.extend([str(table['weight']['rows']),str(root/'benchmarks/engram-replay-v2'/job['ids_file']),str(spec['workers']),'normal','sorted','--io-mode',spec['io_mode'],'--latency'])
if spec.get('verify'):command.append('--verify-buffered')
def state():
 mem={l.split(':')[0]:int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines()if l.split()[1].isdigit()}
 gtt=int(Path('/sys/class/drm/card0/device/mem_info_gtt_used').read_text())
 if mem['MemAvailable']<8*2**30:raise RuntimeError('Memory floor breached')
 if spec['regime']=='resident' and gtt<90*2**30:raise RuntimeError('Model not resident')
 if spec['regime']=='unloaded' and gtt>10*2**30:raise RuntimeError('Unexpected GPU residency')
 return {'memory':{k:mem[k]for k in ('MemAvailable','Cached','SwapFree')},'gtt':gtt,'psi':Path('/proc/pressure/memory').read_text(),'diskstats':Path('/proc/diskstats').read_text()}
before=state();start=time.time_ns();r=subprocess.run(command,capture_output=True,text=True,timeout=30);after=state()
if r.returncode:raise RuntimeError(r.stderr)
value=json.loads(r.stdout.strip());value.update({'before':before,'after':after,'wall_start_ns':start,'wall_end_ns':time.time_ns()})
print(json.dumps(value))
'''

def main():
 p=argparse.ArgumentParser();p.add_argument('--regime',choices=('resident','unloaded'),default='resident');p.add_argument('--max-pairs',type=int,default=72);p.add_argument('--seed',type=int,default=20261204);a=p.parse_args()
 stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ');rid='storage-'+stamp+'-'+a.regime
 manifest=json.loads((W/'benchmarks/engram-replay-v2/manifest.json').read_text())
 jobs=[x for x in manifest['jobs']if x['start']==65536]
 assert len(jobs)==4
 cases=[dict(job=j,workers=w,io_mode=mode,rep=r,regime=a.regime)for j in jobs for w in(1,16,64)for mode in('buffered','direct')for r in range(3)]
 random.Random(a.seed).shuffle(cases)
 progress=W/'results'/('storage-'+a.regime+'-completed.json')
 done=json.loads(progress.read_text())if progress.exists()else{}
 output=W/'results'/(rid+'.jsonl');history=[];expected={}
 for old in (W/'results').glob('storage-*.jsonl'):
  for line in old.read_text().splitlines():
   row=json.loads(line);expected.setdefault(row['ids_sha256'],row['output_fnv64'])
 config=W/'config/prefill-final.conf'
 count=0
 with Window(rid)as window:
  if a.regime=='resident':window.start(config,rid)
  window.sample(rid)
  for index,case in enumerate(cases):
   job=case['job'];key=f"{job['ids_sha256']}:{case['workers']}:{case['io_mode']}:{case['rep']}"
   if key in done:continue
   if count>=a.max_pairs or window.remaining()<80:break
   hosts=['andromeda','vivian']
   if index%2:hosts.reverse()
   pair=[]
   for host in hosts:
    spec={**case,'verify':case['rep']==2};args=[sys.executable,'-c',REMOTE_PROGRAM]
    if host=='vivian':args=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','node0','timeout','40','python3','-c',shlex.quote(REMOTE_PROGRAM)]
    specfile=W/'receipts'/(rid+'-'+str(index)+'-'+host+'-spec.json');specfile.write_text(json.dumps(spec))
    # stdin is supplied by a tiny launcher; the command tree and remote task have independent deadlines.
    driver='import subprocess,sys; r=subprocess.run(sys.argv[2:],input=open(sys.argv[1],"rb").read());raise SystemExit(r.returncode)'
    name=f'pair{index}-{host}'
    window.run([sys.executable,'-c',driver,str(specfile),*args],name,timeout=45,cwd=W,minimum=35)
    logfile=window.path.with_name(window.path.stem+'-'+name+'.log')
    value=json.loads(logfile.read_text().splitlines()[-1]);value.update({k:job[k]for k in('window','start','layer','rank_assignment','ids_sha256')})
    value.update(host=host,regime=a.regime,repetition=case['rep'],case_key=key,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=W/'worktree',text=True).strip(),trial_order=index,host_order=hosts.index(host))
    if job['ids_sha256']in expected:assert value['output_fnv64']==expected[job['ids_sha256']],'Different lookup bytes'
    expected[job['ids_sha256']]=value['output_fnv64'];pair.append(value)
   assert pair[0]['output_fnv64']==pair[1]['output_fnv64']
   with output.open('a')as f:
    for value in pair:f.write(json.dumps(value)+'\n')
   done[key]=rid;temp=progress.with_suffix('.tmp');temp.write_text(json.dumps(done,indent=2)+'\n');temp.replace(progress)
   count+=1;print(json.dumps({'pair':count,'case':key,'remaining_s':window.remaining()}),flush=True)
 print(json.dumps({'run':rid,'completed_pairs_this_window':count,'completed_total':len(done),'planned_pairs':len(cases),'result':str(output)}),flush=True)

if __name__=='__main__':main()
