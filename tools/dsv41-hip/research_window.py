#!/usr/bin/env python3
"""Deadline-controlled private experiments with an independent recovery watchdog."""
import argparse
import contextlib
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

W = Path.home() / 'tfp/prefill-optimization'
PROD = Path.home() / 'tfp/run/conf/production-vision.conf'
TOOLS = Path.home() / 'tfp/deploy-1m-vision/19e0e7d66b38/tools/dsv41-hip'


def validate_extended_window(path, minutes, workload_tokens):
    """Narrow, expiring user authorization; the default twenty-minute cap is unchanged."""
    if minutes<=20:return None
    if path is None:raise ValueError('Extended one-million-token windows require explicit recorded user approval')
    path=Path(path);raw=path.read_bytes();r=json.loads(raw)
    if not(r.get('approved')is True and r.get('schema')=='strixfold-extended-prefill-approval/1'
           and workload_tokens==r.get('tokens')==1000000 and 20<minutes<=r.get('max_minutes',0)<=40):
        raise ValueError('Approval does not cover this exact workload/window')
    expiry=datetime.datetime.fromisoformat(r['expires_utc'])
    if expiry.tzinfo is None or datetime.datetime.now(datetime.timezone.utc)>=expiry:
        raise ValueError('Extended-window approval expired or lacks its time zone')
    return dict(path=str(path.resolve()),sha256=hashlib.sha256(raw).hexdigest())


def update(path, **changes):
    with path.with_suffix('.state-lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(path.read_text()) if path.exists() else {}
        state.update(changes)
        temp = path.with_suffix('.tmp-' + str(os.getpid()))
        temp.write_text(json.dumps(state, indent=2) + '\n')
        temp.replace(path)
        return state


def pid_start(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    except OSError:
        return None


def terminate_owned(state):
    pid = state.get('child_pid')
    if not pid or pid_start(pid) != state.get('child_start'):
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGTERM)
    time.sleep(1)
    if pid_start(pid) == state.get('child_start'):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pid, signal.SIGKILL)


def lifecycle(config, action, run=None, tools=TOOLS):
    env = os.environ.copy()
    env['TF_SERVE_CONF'] = str(config)
    env.pop('RUN_ID', None)
    if run:
        env['RUN_ID'] = run
    return (['bash', '-c', 'source "$HOME/tfp/env.sh"; exec ./first_light.sh "$1"', 'lifecycle', action], Path(tools), env)


def invoke(args, log, timeout, cwd=None, env=None, state=None):
    with log.open('ab') as f:
        p = subprocess.Popen(args, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        if state:
            update(state, child_pid=p.pid, child_start=pid_start(p.pid))
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            terminate_owned({'child_pid': p.pid, 'child_start': pid_start(p.pid)})
            p.wait(timeout=10)
            raise
        finally:
            if state:
                update(state, child_pid=None, child_start=None)
        if rc:
            raise subprocess.CalledProcessError(rc, args)


def recover(path):
    with path.with_suffix('.recovery-lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        s = json.loads(path.read_text())
        if s.get('restored'):
            return
        if s.get('finished'):
            raise RuntimeError('Prior recovery failed; preserve evidence for manual recovery')
        end = s['overall_deadline']
        update(path, recovering=True, recovery_started=time.monotonic())
        errors = []
        for sampler in s.get('samplers',[]):
            terminate_owned(sampler)
        log = path.with_suffix('.recovery.log')
        for config, rid in reversed(s['private_runs']):
            try:
                a, cwd, env = lifecycle(Path(config), 'down', rid)
                invoke(a, log, min(45, max(1, end-time.monotonic())), cwd, env)
            except Exception as e:
                errors.append('private shutdown: ' + str(e))
        try:
            target = Path(s.get('recovery_config', str(PROD)))
            if s.get('baseline_snapshot'):
                import hashlib
                if hashlib.sha256(target.read_bytes()).hexdigest() != s['baseline_config_sha256']:
                    raise RuntimeError('Recovery snapshot config changed; refuse a different deployment')
            a, cwd, env = lifecycle(target, 'up')
            invoke(a, log, min(180, max(1, end-time.monotonic())), cwd, env)
            a, cwd, env = lifecycle(target, 'status')
            invoke(a, log, min(20, max(1, end-time.monotonic())), cwd, env)
            audit = ([sys.executable, str(Path(__file__).with_name('live_state.py')), '--verify', s['baseline_snapshot']]
                     if s.get('baseline_snapshot') else [sys.executable, str(W/'scripts/final_state_check.py')])
            invoke(audit, log,
                   min(30, max(1, end-time.monotonic())), W)
        except Exception as e:
            errors.append('production recovery: ' + str(e))
        update(path, restored=not errors, recovery_errors=errors, recovery_finished=time.monotonic())
        if errors:
            raise RuntimeError('; '.join(errors))


def latest_memory(path):
    try:
        with Path(path).open('rb') as f:
            f.seek(0,2);f.seek(max(0,f.tell()-131072));tail=f.read()
        lines=tail.splitlines()
        if tail and not tail.endswith(b'\n'):lines=lines[:-1]
        return json.loads(lines[-1]) if lines else None
    except (OSError,ValueError):
        return None


def watchdog(path):
    while True:
        s = json.loads(path.read_text())
        if s.get('restored') or s.get('finished'):
            return
        if s.get('recovering'):
            time.sleep(.5)
            continue
        dead = pid_start(s['controller_pid']) != s['controller_start']
        resource_error=None
        for sampler in s.get('samplers',[]):
            value=latest_memory(sampler['path'])
            if value and value['memory']['MemAvailable']<8*2**30:resource_error='Available memory below8GiB'
            if time.monotonic()-sampler['started']>15 and (not value or time.time_ns()-value['wall_ns']>15e9):resource_error='Resource sampler missing/stale'
        if resource_error:update(path,resource_error=resource_error)
        if s.get('shutdown_attempted') and (dead or resource_error or time.monotonic() >= s['work_deadline']):
            if not s.get('recovering'):
                terminate_owned(s)
            recover(path)
            return
        if dead:
            return
        time.sleep(.5)


class Window:
    def __init__(self, label, root=W, minutes=20, recovery_minutes=5, check=True, watch=True, recovery_config=None,
                 extended_approval=None,workload_tokens=None):
        if not 0 < recovery_minutes < minutes <= 40:
            raise ValueError('Window duration/recovery reserve is invalid')
        self.authorization=validate_extended_window(extended_approval,minutes,workload_tokens)
        if minutes>20 and recovery_minutes<5:raise ValueError('Extended windows retain at least5minutes recovery')
        self.extended_approval,self.workload_tokens=extended_approval,workload_tokens
        if watch and not os.environ.get('TMUX'):
            raise RuntimeError('Run lifecycle controllers inside a persistent tmux session')
        self.root, self.check, self.watch = Path(root), check, watch
        self.seconds, self.reserve = minutes*60, recovery_minutes*60
        self.path = self.root/'receipts'/(label+'-window.json')
        if self.path.exists():
            raise FileExistsError(self.path)
        self.lock = None
        self.watcher = None
        self.recovery_config = Path(recovery_config) if recovery_config else PROD

    def remaining(self):
        s = json.loads(self.path.read_text())
        return s['work_deadline'] - time.monotonic()

    def run(self, args, name, timeout=120, cwd=None, env=None, minimum=1):
        left = self.remaining()
        s = json.loads(self.path.read_text())
        if left < minimum or s.get('recovering') or s.get('restored'):
            raise TimeoutError('Work budget exhausted; recovery takes precedence')
        update(self.path, operation=name)
        invoke(args, self.path.with_name(self.path.stem+'-'+name+'.log'), min(timeout,left), cwd, env, self.path)

    def start(self, config, rid, launcher=None):
        config = Path(config).resolve()
        if not config.is_relative_to((self.root/'config').resolve()):
            raise ValueError('Only private investigation configs may be started')
        if launcher is not None:
            launcher = Path(launcher).resolve()
            if not launcher.is_relative_to((self.root/'deploy').resolve()) or not (launcher/'first_light.sh').is_file():
                raise ValueError('Candidate launcher must be inside an investigation bundle')
        s = json.loads(self.path.read_text())
        update(self.path, private_runs=s['private_runs']+[[str(config),rid]])
        # Recovery and stop continue using the immutable original launcher and recorded run/configuration.
        a,cwd,env = lifecycle(config,'up',rid,tools=launcher if launcher is not None else TOOLS)
        self.run(a,'start-'+rid,180,cwd,env,minimum=120)

    def sample(self, rid):
        samplers=[]
        for host in ('andromeda','vivian'):
            path=self.root/'profiles'/(rid+'-'+host+'.jsonl')
            output=path.open('xb')
            duration=str(int(self.seconds))
            args=[sys.executable,str(self.root/'scripts/resource_sample.py'),'--seconds',duration]
            if host=='vivian':args=['ssh','-o','BatchMode=yes','node0','timeout',str(int(self.seconds)+10),'python3','tfp/prefill-optimization/scripts/resource_sample.py','--seconds',duration]
            p=subprocess.Popen(args,stdout=output,stderr=subprocess.DEVNULL,start_new_session=True)
            output.close()
            samplers.append(dict(child_pid=p.pid,child_start=pid_start(p.pid),path=str(path),started=time.monotonic()))
        update(self.path,samplers=samplers)

    def stop(self, config, rid):
        a,cwd,env = lifecycle(config,'down',rid)
        self.run(a,'stop-'+rid,45,cwd,env)
        s = json.loads(self.path.read_text())
        update(self.path, private_runs=[x for x in s['private_runs'] if x != [str(Path(config).resolve()),rid]])

    def __enter__(self):
        if self.authorization:
            current=validate_extended_window(self.extended_approval,self.seconds/60,self.workload_tokens)
            if current!=self.authorization:raise RuntimeError('Extended-window authorization changed')
        self.lock = (self.root/'research-window.lock').open('a')
        try:
            fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if self.check:
                now = time.monotonic()
                for prior in (self.root/'receipts').glob('*-window.json'):
                    state = json.loads(prior.read_text())
                    end = state.get('manual_recovery_finished', state.get('recovery_finished'))
                    if state.get('restored') and end is not None and 0 <= now-end < 60:
                        raise RuntimeError('Keep the restored active service available for at least 60 seconds between windows')
                snapshot = self.path.with_suffix('.baseline.json')
                invoke([sys.executable, str(Path(__file__).with_name('live_state.py')), '--capture', str(snapshot)],
                       self.path.with_suffix('.preflight.log'),45,self.root)
                baseline = json.loads(snapshot.read_text())
                self.recovery_config = Path(baseline['recovery_config'])
        except BaseException:
            self.lock.close()
            raise
        start = time.monotonic()
        update(self.path, controller_pid=os.getpid(), controller_start=pid_start(os.getpid()),
               started=start, work_deadline=start+self.seconds-self.reserve, overall_deadline=start+self.seconds,
               shutdown_attempted=False, private_runs=[], restored=False, recovering=False,
               extended_authorization=self.authorization,workload_tokens=self.workload_tokens)
        update(self.path, recovery_config=str(self.recovery_config))
        if self.check:
            update(self.path, baseline_snapshot=str(snapshot), baseline_config_sha256=baseline['config_sha256'])
        if self.watch:
            self.watcher = subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--watchdog',str(self.path)],
                                            stdout=self.path.with_suffix('.watchdog.log').open('ab'),
                                            stderr=subprocess.STDOUT,start_new_session=True)
        update(self.path,shutdown_attempted=True)
        try:
            a,cwd,env = lifecycle(self.recovery_config,'down')
            self.run(a,'stop-production',45,cwd,env)
            if self.check:
                # The lock holder can exit just after down reports success. Confirm release before any build/probe.
                self.run(['flock', '-w', '10', '/var/tmp/halo-gpu.lock', 'true'], 'gpu-released-andromeda', 15)
                self.run(['ssh', '-o', 'BatchMode=yes', 'node0', 'flock', '-w', '10',
                          '/var/tmp/halo-gpu.lock', 'true'], 'gpu-released-vivian', 20)
        except BaseException:
            recover(self.path)
            self.lock.close()
            raise
        return self

    def __exit__(self, kind, value, tb):
        try:
            recover(self.path)
        finally:
            update(self.path,finished=True,work_error=str(value) if value else None)
            if self.watcher:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self.watcher.wait(timeout=5)
            self.lock.close()
        return False


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--watchdog',type=Path,required=True);a=p.parse_args()
    watchdog(a.watchdog)
