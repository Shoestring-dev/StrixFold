#!/usr/bin/env bash
# Prepare matching opt-in configurations only; never stop or start either engine.
set -euo pipefail
case "${1:-help}" in
  help|-h|--help)
    printf '%s\n' 'Usage: prepare-dma-prefill.sh speed|cpu' \
      'Creates matching separate configurations on Andromeda and node0.' \
      'Model startup, production config and existing caches remain under operator control.'
    exit 0 ;;
  speed|cpu) [[ $# == 1 ]] || exit 2 ;;
  *) printf 'Expected speed or cpu.\n' >&2; exit 2 ;;
esac
python3 - "$1" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

# Qualification is recorded in evidence/dma-gains-20261206/DELIVERY.json.
CPU_PROFILE_QUALIFIED = True
SPEED_PROFILE_QUALIFIED = True
profile = sys.argv[1]
if profile == 'speed' and not SPEED_PROFILE_QUALIFIED:
    raise SystemExit('The speed profile lacks final confidence qualification in this release.')
if profile == 'cpu' and not CPU_PROFILE_QUALIFIED:
    raise SystemExit('The CPU profile is not qualified in this release.')

workspace = Path.home() / 'tfp/prefill-optimization'
bundle = 'dma-adaptive-cadence-v1'
commit = '7c845b73210d63aa71094fb6385dc3afce703ac8'
deploy = workspace / 'deploy' / bundle
metadata = json.loads((deploy / 'DEPLOY.json').read_text())
if metadata['commit'] != commit:
    raise SystemExit('Expected tested build is absent or has a different identity.')
files = json.loads((deploy / 'NATIVE-SHA256.json').read_text())
for name, digest in files.items():
    if hashlib.sha256((deploy / name).read_bytes()).hexdigest() != digest:
        raise SystemExit('Local native file differs from the tested artifact: ' + name)

verify_remote = '''import hashlib,json
from pathlib import Path
p=Path.home()/'tfp/prefill-optimization/deploy/dma-adaptive-cadence-v1'
r=json.loads((p/'DEPLOY.json').read_text())
assert r['commit']=='7c845b73210d63aa71094fb6385dc3afce703ac8'
files=json.loads((p/'NATIVE-SHA256.json').read_text())
assert all(hashlib.sha256((p/n).read_bytes()).hexdigest()==h for n,h in files.items())
print('Remote tested native artifact verified')
'''
subprocess.run(['ssh', '-o', 'BatchMode=yes', 'node0', 'python3 -'],
               input=verify_remote, text=True, check=True, timeout=30)

base = workspace / 'config/strixfold-dma-on.conf'
settings = {
    'TF_COLL_BULK': 'rdma_dmabuf', 'TF_COLL_BULK_PROGRESS': 'worker',
    'TF_COLL_BULK_INFLIGHT': '2', 'TF_COLL_BULK_SCHED': 'oldest_first',
    'TF_COLL_BULK_CHUNK_MIB': '4', 'TF_COLL_BULK_WINDOW': '4',
    'TF_COLL_BULK_SIGNAL_EVERY': '1', 'TF_COLL_BULK_CPU': '7',
    'TF_COLL_BULK_PRODUCER_FENCE': 'event',
    'TF_COLL_BULK_PRODUCER_TILES': '2' if profile == 'speed' else '1',
    'TF_COLL_BULK_PRODUCER_POLL_US': '0' if profile == 'speed' else '25',
    'TF_COLL_BULK_PRODUCER_POLL_MIN_ROWS': '0' if profile == 'speed' else '2048',
}
flags = ' '.join(k + '=' + v for k, v in settings.items())
cache = f'vision-dma-prefill-{profile}-{commit[:12]}'
suffix = (
    '\n\n# Qualified optional profile; existing production config and cache roots preserved.\n'
    f"DEPLOY_DIR='$HOME/tfp/prefill-optimization/deploy/{bundle}'\n"
    f"PROMPT_DISK_DIR='$HOME/strixfold-cache/{cache}'\n"
    f"STRIXFOLD_PREFILL_ENV='{flags}'\n"
    'WRAP0="${WRAP0:-} /usr/bin/env -u TF_COLL_BULK_PRODUCER_POLL_FILE -u TF_DS_PREFILL_PRODUCER_TILES_FILE $STRIXFOLD_PREFILL_ENV"\n'
    'WRAP1="${WRAP1:-} /usr/bin/env -u TF_COLL_BULK_PRODUCER_POLL_FILE -u TF_DS_PREFILL_PRODUCER_TILES_FILE $STRIXFOLD_PREFILL_ENV"\n'
    'unset STRIXFOLD_PREFILL_ENV\n'
)
content = base.read_bytes() + suffix.encode()
config = workspace / 'config' / f'strixfold-prefill-{profile}-{commit[:12]}.conf'
if config.is_symlink():
    raise SystemExit('Refusing a symlink configuration destination.')
if config.exists():
    if config.read_bytes() != content:
        raise SystemExit('Existing configuration differs; review it instead of overwriting: ' + str(config))
else:
    fd = os.open(config, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'wb') as out:
        out.write(content)
subprocess.run(['bash', '-n', str(config)], check=True)
relative = str(config.relative_to(Path.home()))
expected = hashlib.sha256(content).hexdigest()
remote_write = '''import hashlib,os,sys
from pathlib import Path
p=Path.home()/''' + repr(relative) + '''
data=sys.stdin.buffer.read()
assert hashlib.sha256(data).hexdigest()==''' + repr(expected) + '''
assert not p.is_symlink()
p.parent.mkdir(parents=True,exist_ok=True)
if p.exists():
    assert p.read_bytes()==data,'Remote configuration differs; refuse overwrite'
else:
    fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'wb')as f:f.write(data)
print('Matching remote configuration verified')
'''
subprocess.run(['ssh', '-o', 'BatchMode=yes', 'node0',
                'python3 -c ' + shlex.quote(remote_write)],
               input=content, check=True, timeout=30)
print('Prepared ' + str(config))
print('Both configuration SHA256=' + expected)
print('This command did not restart either engine.')
PY
