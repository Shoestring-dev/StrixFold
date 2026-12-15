#!/usr/bin/env python3
"""Capture and verify the active two-rank deployment without assuming a production version."""
import argparse
import base64
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import urllib.request

HEALTH = 'http://192.168.100.79:8081/health'
KIT_CHECK = r'''
def check_kit(manifest):
 for obj in json.loads(manifest.read_text())['objects']:
  data=(manifest.parent/obj['file']).read_bytes()
  if len(data)!=obj['bytes'] or hashlib.sha256(data).hexdigest()!=obj['sha256']:
   raise RuntimeError('Active kit object integrity mismatch: '+obj['file'])
'''
READ_HOST = KIT_CHECK + r'''
import base64,hashlib,json,os,socket,subprocess
from pathlib import Path
h=Path.home();run=(h/'tfp/run/serve/latest').resolve();rank=1 if socket.gethostname().lower().startswith('andromeda')else 0
resolved=json.loads((run/f'resolved-rank{rank}.json').read_text());conf=Path(resolved['config'])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def proc(file):
 try:
  pid=int(file.read_text());p=Path('/proc')/str(pid);f=(p/'stat').read_text().rsplit(')',1)[1].split()
  return dict(pid=pid,ppid=int(f[1]),alive=f[0]not in('Z','X'),exe=str((p/'exe').resolve()))
 except(OSError,ValueError):return dict(alive=False)
engine=proc(run/f'rank{rank}.pid');lock=proc(run/'lock.pid');owners=[];f=Path('/var/tmp/halo-gpu.lock')
if f.exists():
 st=f.stat()
 for line in Path('/proc/locks').read_text().splitlines():
  a=line.split()
  if len(a)<6 or a[1]!='FLOCK' or a[3]!='WRITE':continue
  major,minor,inode=a[5].split(':')
  if int(major,16)==os.major(st.st_dev)and int(minor,16)==os.minor(st.st_dev)and int(inode)==st.st_ino:owners.append(int(a[4]))
env={}
if engine.get('alive'):
 for item in(Path('/proc')/str(engine['pid'])/'environ').read_bytes().split(b'\0'):
  if item.startswith(b'TF_COLL_BULK=')or item.startswith(b'TF_COLL_BULK_'):
   k,v=item.decode().split('=',1);env[k]=v
deploy=Path(resolved['deploy']['dir']);kit=deploy/'native-hip/share/tensorfold/hip/gfx1151/dsv41/manifest.json'
check_kit(kit)
gtt=Path('/sys/class/drm/card0/device/mem_info_gtt_used');ports={}
for port in(8081,8181):
 with socket.socket()as s:s.settimeout(1);ports[str(port)]=s.connect_ex(('127.0.0.1',port))==0
original=h/'tfp/run/conf/production-vision.conf';source=h/'tfp/src/TensorFold'
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
git=lambda *args:subprocess.check_output(['git','-C',str(source),*args],text=True).strip()
print(json.dumps(dict(home=str(h),rank=rank,run=str(run),config=str(conf),config_b64=base64.b64encode(conf.read_bytes()).decode(),config_sha256=sha(conf),deploy=str(deploy),commit=json.loads((deploy/'DEPLOY.json').read_text())['commit'],kit_sha256=sha(kit),engine=engine,lock=lock,gpu_lock_owned=bool(set(owners)&{lock.get('pid'),lock.get('ppid')}),gtt_bytes=int(gtt.read_text())if gtt.exists()else 0,available_bytes=available,binary_sha256=sha(Path(engine['exe']))if engine.get('alive')else None,bulk_env=env,listeners=ports,original_config_sha256=sha(original),original_current=str((h/'tfp/deploy-1m-vision/current').resolve()),source_head=git('rev-parse','HEAD'),source_branch=git('branch','--show-current'),source_status=git('status','--porcelain'))))
'''


def inspect(host):
    command = ['python3', '-'] if host == 'andromeda' else [
        'ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'node0', 'python3', '-']
    r = subprocess.run(command, input=READ_HOST, capture_output=True, text=True, timeout=30)
    if r.returncode:
        raise RuntimeError(host + ': ' + r.stderr)
    return host, json.loads(r.stdout)


def current():
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        hosts = dict(pool.map(inspect, ('andromeda', 'vivian')))
    with urllib.request.urlopen(HEALTH, timeout=15) as r:
        health = json.load(r)
    for host, state in hosts.items():
        if not state['engine']['alive'] or not state['lock']['alive'] or not state['gpu_lock_owned']:
            raise RuntimeError(host + ': missing real rank or GPU lock')
        if state['gtt_bytes'] < 90 * 2**30 or state['listeners']['8181']:
            raise RuntimeError(host + ': missing resident model or private listener active')
    if health['status'] != 'ok' or health['warming']:
        raise RuntimeError('Active API is not ready')
    return hosts, health


def public_state(hosts):
    return {name: {k: v for k, v in state.items() if k != 'config_b64'}
            for name, state in hosts.items()}


def capture(path):
    path = Path(path)
    hosts, health = current()
    if health['live']['connections'] or health['live']['waiting']:
        raise RuntimeError('Active inference is busy; do not interrupt it')
    if any(h['available_bytes'] < 8 * 2**30 for h in hosts.values()):
        raise RuntimeError('Available memory below 8GiB; do not start an experiment')
    if len({h['config_sha256'] for h in hosts.values()}) != 1:
        raise RuntimeError('Active config differs between ranks')
    if len({(h['commit'], h['kit_sha256']) for h in hosts.values()}) != 1:
        raise RuntimeError('Active deployments differ between ranks')
    config = path.with_suffix('.conf')
    body = base64.b64decode(hosts['andromeda']['config_b64'])
    with config.open('xb') as out:
        out.write(body)
    config.chmod(0o600)
    relative = config.relative_to(Path.home())
    writer = ('import sys;from pathlib import Path;p=Path.home()/sys.argv[1];'
              'p.parent.mkdir(parents=True,exist_ok=True);'
              'f=p.open("xb");f.write(sys.stdin.buffer.read());f.close();p.chmod(0o600)')
    remote = 'python3 -c ' + shlex.quote(writer) + ' ' + shlex.quote(str(relative))
    subprocess.run(['ssh', '-o', 'BatchMode=yes', 'node0', remote], input=body,
                   capture_output=True, timeout=30, check=True)
    snapshot = dict(schema='strixfold-live-state/1', recovery_config=str(config),
                    config_sha256=hashlib.sha256(body).hexdigest(), hosts=public_state(hosts),
                    expected_health={k: health[k] for k in ('model', 'context_length', 'max_batch_size')})
    with path.open('x') as out:
        json.dump(snapshot, out, indent=2)
        out.write('\n')
    path.chmod(0o600)
    return snapshot


def verify(path):
    snapshot = json.loads(Path(path).read_text())
    hosts, health = current()
    keys = ('config_sha256', 'commit', 'kit_sha256', 'binary_sha256', 'bulk_env',
            'original_config_sha256', 'original_current', 'source_head', 'source_branch', 'source_status')
    for host, actual in hosts.items():
        expected = snapshot['hosts'][host]
        for key in keys:
            if actual[key] != expected[key]:
                raise RuntimeError(f'{host}: recovery changed {key}')
    for key, value in snapshot['expected_health'].items():
        if health[key] != value:
            raise RuntimeError('Recovery changed ' + key)
    return dict(passed=True, hosts=public_state(hosts),
                health={k: health[k] for k in ('status', 'warming', 'context_length', 'max_batch_size')})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--capture', type=Path)
    group.add_argument('--verify', type=Path)
    a = p.parse_args()
    result = capture(a.capture) if a.capture else verify(a.verify)
    print(json.dumps(dict(passed=True, recovery_config=result.get('recovery_config'))))
