#!/usr/bin/env python3
"""Same-bundle progress, queue and signaling matrix with both buffer layouts."""
import argparse
import datetime
import json
import re
import subprocess
import sys

from research_window import Window,W


def main():
 p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);a=p.parse_args()
 if not re.fullmatch('[A-Za-z0-9_-]+',a.bundle):raise ValueError('Literal bundle only')
 identity=json.loads((W/'deploy'/a.bundle/'DEPLOY.json').read_text())
 stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ');rid='overlap-'+stamp+'-tuning'
 settings=[('legacy','inline',1,1),('rdma_dmabuf','inline',1,1)]+[('rdma_dmabuf','worker',n,k)for n in(1,2)for k in(1,4,8)]
 measurements=[]
 with Window(rid)as window:
  window.sample(rid)
  for mode,progress,inflight,signal in settings:
   for inplace in(False,True):
    name=f'{mode}-{progress}-n{inflight}-s{signal}-'+('inplace'if inplace else'separate')
    prefix=W/'results'/(rid+'-'+name)
    cmd=[sys.executable,str(W/'worktree/tools/dsv41-hip/bulk_research.py'),'collective-pair','--bundle',a.bundle,'--modes',mode,'--bulk-progress',progress,'--inflight',str(inflight),'--signal-every',str(signal),'--chunk-mib','4','--window','4','--reps','50','--warmups','5','--prefix',str(prefix)]
    if inplace:cmd+=['--inplace']
    window.run(cmd,name,150,W,minimum=150)
    measurements.append(dict(mode=mode,progress=progress,inflight=inflight,signal_every=signal,chunk_mib=4,window=4,inplace=inplace,prefix=str(prefix)))
  (W/'results'/(rid+'-identity.json')).write_text(json.dumps(dict(bundle=identity,measurements=measurements),indent=2))
 print(json.dumps(dict(run=rid,restored=True)),flush=True)

if __name__=='__main__':main()
