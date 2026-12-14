#!/usr/bin/env python3
"""Finalize both private ROCprof processes before rank1's intentional _exit path."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request
from research_window import W

# Each child validates the recorded rank PID and executable before arming a signal.
# The start-time check prevents an old timer from signaling a reused PID.
WORKER = r'''
import json,os,signal,sys,time
from pathlib import Path
rid,rank,target=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
w=Path.home()/'tfp/prefill-optimization'
pid=int((w/'runs'/rid/('rank'+str(rank)+'.pid')).read_text().strip())
proc=Path('/proc')/str(pid)
exe=(proc/'exe').resolve(strict=True)
assert exe.is_relative_to(w/'deploy'), 'Refuse to signal a production executable'
expected='tensorfold-native' if rank==0 else 'tf-dsv41-lanes'
assert exe.name==expected, (exe,expected)
resolved=json.loads((w/'runs'/rid/('resolved-rank'+str(rank)+'.json')).read_text())
env=dict(item.split(b'=',1)for item in(proc/'environ').read_bytes().split(b'\0')if b'='in item)
assert env.get(b'TF_DS_CONF')==resolved['config_sha256'].encode(), 'Recorded run configuration differs'
if rank==1:
 assert env.get(b'TF_TFP_RUN')==str(w/'runs'/rid).encode(), 'Follower belongs to another run'
start=(proc/'stat').read_text().rsplit(')',1)[1].split()[19]
print(json.dumps(dict(rank=rank,pid=pid,armed=True)),flush=True)
while time.monotonic_ns()<target:
 time.sleep(max(0,min(.01,(target-time.monotonic_ns())/1e9)))
assert (proc/'stat').read_text().rsplit(')',1)[1].split()[19]==start, 'PID changed'
os.kill(pid,signal.SIGTERM)
print(json.dumps(dict(rank=rank,pid=pid,signaled_ns=time.monotonic_ns())),flush=True)
end=time.monotonic()+8
while time.monotonic()<end:
 try:
  fields=(proc/'stat').read_text().rsplit(')',1)[1].split()
  if fields[19]!=start or fields[0]=='Z':break
 except FileNotFoundError:break
 time.sleep(.02)
else:raise RuntimeError('Profiler did not exit before lifecycle cleanup')
print(json.dumps(dict(rank=rank,pid=pid,exited=True)),flush=True)
'''


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run')
    args = p.parse_args()
    if not re.fullmatch(r'(?:research|dma)-[A-Za-z0-9_-]+', args.run):
        raise ValueError('Only owned research runs may be finalized')
    with urllib.request.urlopen('http://192.168.100.79:8181/health', timeout=10) as response:
        h = json.load(response)
    if h['live']['connections'] or h['live']['waiting']:
        raise RuntimeError('Private engine must be idle before profiler finalization')
    c0, c1 = [json.loads((W/'profiles'/(args.run+suffix)).read_text())
              for suffix in ('-clock.json', '-clock-end.json')]
    d0 = c0['monotonic_ns']-c0['local_midpoint_monotonic_ns']
    d1 = c1['monotonic_ns']-c1['local_midpoint_monotonic_ns']
    elapsed = c1['local_midpoint_monotonic_ns']-c0['local_midpoint_monotonic_ns']
    target = time.monotonic_ns()+3_000_000_000
    remote = target+d0+(d1-d0)*(target-c0['local_midpoint_monotonic_ns'])//elapsed
    import shlex
    processes = [subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','node0',
                                  shlex.join(['python3','-u','-c',WORKER,args.run,'0',str(remote)])],
                                 stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True),
                 subprocess.Popen([sys.executable,'-u','-c',WORKER,args.run,'1',str(target)],
                                  stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)]
    failures = []
    for process in processes:
        out, err = process.communicate(timeout=15)
        print(out, end='', flush=True)
        if process.returncode:
            failures.append(err)
    if failures:
        raise RuntimeError('; '.join(failures))


if __name__ == '__main__':
    main()
