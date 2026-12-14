#!/usr/bin/env python3
"""Prepare a read-only recovery snapshot, or explicitly restart only the captured 7c service.

--prepare never stops a process. --restart requires the operator's production-interruption approval.
The existing independent recovery watchdog performs the restart; research-window preflight is not bypassed.
"""
import argparse
import base64
import concurrent.futures
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

import live_state
import research_window as rw

SOURCE = Path(__file__).resolve().parents[2]
ACTIVE = '7c845b73210d63aa71094fb6385dc3afce703ac8'


def inspect(host):
    # Keep the normal inspector intact. Additional fields prove that the recorded process loaded this config,
    # that its PID has not been reused, and that no foreign process holds the GPU lock.
    program = live_state.READ_HOST + '''
p=Path('/proc')/str(engine.get('pid',0));loaded={}
if engine.get('alive'):
 loaded=dict(v.decode().split('=',1)for v in(p/'environ').read_bytes().split(b'\\0')if b'='in v)
print(json.dumps(dict(gpu_lock_owners=owners,loaded_conf=loaded.get('TF_DS_CONF'),loaded_deploy=loaded.get('TF_DS_DEPLOY'),engine_start=p.joinpath('stat').read_text().rsplit(')',1)[1].split()[19]if engine.get('alive')else None)))
'''
    command = ['python3', '-'] if host == 'andromeda' else ['ssh', '-o', 'BatchMode=yes', 'node0', 'python3', '-']
    result = subprocess.run(command, input=program, text=True, capture_output=True, check=True, timeout=30)
    state, extra = [json.loads(line) for line in result.stdout.splitlines()]
    state.update(extra)
    return host, state


def read_live():
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        hosts = dict(pool.map(inspect, ('andromeda', 'vivian')))
    with urllib.request.urlopen(live_state.HEALTH, timeout=15) as response:
        return hosts, json.load(response)


def validate(hosts, health, frozen):
    if health['status'] != 'ok' or health['warming'] or health['live']['connections'] or health['live']['waiting']:
        raise RuntimeError('Current production must be healthy and idle before a repair restart')
    if len({s['config_sha256'] for s in hosts.values()}) != 1 or len({Path(s['run']).name for s in hosts.values()}) != 1:
        raise RuntimeError('Ranks disagree about the active config or run')
    for state in hosts.values():
        binary = 'tensorfold-native' if state['rank'] == 0 else 'tf-dsv41-lanes'
        if (state['commit'] != ACTIVE or state['loaded_deploy'] != ACTIVE or not state['engine']['alive']
                or state['loaded_conf'] != state['config_sha256']
                or state['binary_sha256'] != frozen['native-hip/bin/' + binary]
                or state['kit_sha256'] != frozen['native-hip/share/tensorfold/hip/gfx1151/dsv41/manifest.json']):
            raise RuntimeError('Refuse to restart an unknown or changed production identity')
        if state['lock']['alive'] or state['gpu_lock_owned'] or state['gpu_lock_owners']:
            raise RuntimeError('This repair applies only to the known absent-helper case, with no foreign lock')
        if state['available_bytes'] < 8 * 2**30 or state['gtt_bytes'] < 90 * 2**30 or state['listeners']['8181']:
            raise RuntimeError('Resident model, memory floor or private-listener precondition failed')


def private_write(path, data):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'wb') as output:
        output.write(data)


def prepare():
    hosts, health = read_live()
    frozen = json.loads((SOURCE/'tools/dsv41-hip/evidence/dma-gains-20261206/artifact/NATIVE-SHA256.json').read_text())
    validate(hosts, health, frozen)
    run = 'gpu-lock-repair-' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    snapshot = rw.W/'receipts'/(run+'.baseline.json')
    config = rw.W/'receipts'/(run+'.conf')
    raw = base64.b64decode(hosts['andromeda']['config_b64'])
    if hashlib.sha256(raw).hexdigest() != hosts['andromeda']['config_sha256']:
        raise RuntimeError('Captured config integrity mismatch')
    private_write(config, raw)
    relative = str(config.relative_to(Path.home()))
    program = ('import os,sys;from pathlib import Path;p=Path.home()/' + repr(relative) +
               ';f=os.fdopen(os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"wb");f.write(sys.stdin.buffer.read());f.close()')
    import shlex
    subprocess.run(['ssh', '-o', 'BatchMode=yes', 'node0', 'python3 -c ' + shlex.quote(program)],
                   input=raw, capture_output=True, check=True, timeout=15)
    data = dict(schema='strixfold-live-state/1', purpose='repair-current-7c-locks-only',
                created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                recovery_config=str(config), config_sha256=hashlib.sha256(raw).hexdigest(),
                hosts=live_state.public_state(hosts),
                expected_health={k: health[k] for k in ('model', 'context_length', 'max_batch_size')})
    private_write(snapshot, (json.dumps(data, indent=2)+'\n').encode())
    return snapshot


def restart(snapshot):
    if not os.environ.get('TMUX'):
        raise RuntimeError('Run the approved restart inside persistent tmux')
    snapshot = snapshot.resolve()
    if not snapshot.is_relative_to(rw.W/'receipts'):
        raise RuntimeError('Use a freshly prepared recovery snapshot')
    saved = json.loads(snapshot.read_text())
    if saved.get('schema') != 'strixfold-live-state/1' or saved.get('purpose') != 'repair-current-7c-locks-only':
        raise RuntimeError('Snapshot is not a lock-repair plan')
    age = (datetime.datetime.now(datetime.timezone.utc) - datetime.datetime.fromisoformat(saved['created_utc'])).total_seconds()
    if not 0 <= age <= 300:
        raise RuntimeError('Prepare a fresh snapshot immediately before the approved restart')
    with (rw.W/'research-window.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        hosts, health = read_live()
        frozen = json.loads((SOURCE/'tools/dsv41-hip/evidence/dma-gains-20261206/artifact/NATIVE-SHA256.json').read_text())
        validate(hosts, health, frozen)
        if any(health[k] != value for k, value in saved['expected_health'].items()):
            raise RuntimeError('Active model or capacity changed since snapshot preparation')
        for host, current in hosts.items():
            before = saved['hosts'][host]
            for key in ('engine', 'engine_start', 'config_sha256', 'binary_sha256', 'kit_sha256', 'run'):
                if before[key] != current[key]:
                    raise RuntimeError('Active service changed since snapshot preparation')
        config = Path(saved['recovery_config'])
        if hashlib.sha256(config.read_bytes()).hexdigest() != saved['config_sha256']:
            raise RuntimeError('Recovery config changed')
        state = snapshot.with_name(snapshot.name.replace('.baseline.json', '-recovery.json'))
        if state.exists():
            raise FileExistsError('Preserve the previous recovery receipt')
        now = time.monotonic()
        rw.update(state, purpose=saved['purpose'], controller_pid=os.getpid(), controller_start=rw.pid_start(os.getpid()),
                  recovery_config=str(config), baseline_snapshot=str(snapshot), baseline_config_sha256=saved['config_sha256'],
                  private_runs=[[str(config), Path(hosts['andromeda']['run']).name]], samplers=[],
                  work_deadline=now, overall_deadline=now+300, shutdown_attempted=True,
                  restored=False, finished=False, recovering=False)
        # The independent watchdog performs down/up of ONLY the captured current run/config. It inherits the
        # research lock, so it remains exclusive and survives loss of this controller during the restart.
        for suffix in ('.watchdog.log', '.recovery.log'):
            private_write(state.with_suffix(suffix), b'')
        with state.with_suffix('.watchdog.log').open('ab') as output:
            watcher = subprocess.Popen([sys.executable, str(Path(rw.__file__).resolve()), '--watchdog', str(state)],
                                       stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
                                       pass_fds=(lock.fileno(),))
            code = watcher.wait(timeout=330)
        result = json.loads(state.read_text())
        if code != 0 or not result.get('restored'):
            raise RuntimeError('Captured production recovery failed; inspect private recovery logs')
        # verify() requires live owned GPU locks, both resident ranks and the original captured identities.
        live_state.verify(snapshot)
        return state


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--restart', type=Path)
    arguments = parser.parse_args()
    path = prepare() if arguments.prepare else restart(arguments.restart)
    print(json.dumps(dict(receipt=str(path), production_restarted=bool(arguments.restart))))
