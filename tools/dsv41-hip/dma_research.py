#!/usr/bin/env python3
"""Run reproducible DMA-on experiments against an immutable bundle, then restore the active service."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from research_window import Window, W

SOURCE = Path(__file__).resolve().parents[2]


def identity(source=SOURCE):
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=source, text=True).strip():
        raise RuntimeError('Commit and freeze the experimental source before a window')
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip()


def private_config(baseline, bundle, rid, extra, timeline=False):
    # Append overrides: preserve the active model, capacity, kernels and all nine bulk settings.
    text = Path(baseline).read_text()
    text += ("\n# Private uncached research; original cache roots remain protected.\n"
             "DEPLOY_DIR='$HOME/tfp/prefill-optimization/deploy/" + bundle + "'\n"
             "SERVE_PORT=8181\nTP_PORT=29720\nTP_DATA_PORT=\n"
             "RUN_ROOT='$HOME/tfp/prefill-optimization/runs'\n"
             "PROMPT_CACHE_GIB=0\nPROMPT_DISK_GIB=0\n"
             "PROMPT_DISK_DIR='$HOME/tfp/prefill-optimization/private-cache/" + rid + "'\n"
             "COLL_STATS=1\nLOGITS_SHA=1\nREADY_TIMEOUT_S=150\nSTOP_TIMEOUT_S=20\n"
             "LOCK_WAIT_S=15\nLOCK_TRIES=1\nPROBE_TIMEOUT_S=45\n")
    if extra or timeline:
        # Existing WRAP includes the selected DMA configuration and dashboard. Do not replace it.
        for rank in (0, 1):
            env = ' '.join(extra)
            if timeline:
                home = '/home/vivian' if rank == 0 else '/home/andromeda'
                env += (f' TF_DS_PREFILL_TRACE=1 TF_DS_PREFILL_TRACE_FILE={home}/tfp/prefill-optimization/profiles/{rid}-rank{rank}.bin'
                        f' /opt/rocm/10.1.0/bin/rocprofv3 --kernel-trace --memory-copy-trace --stats --output-format csv'
                        f' -d {home}/tfp/prefill-optimization/profiles/{rid}/rank{rank} --')
            text += f'WRAP{rank}="/usr/bin/env {env} ${{WRAP{rank}:-}}"\n'
    return text


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bundle', default='rdma-overlap-cadence')
    p.add_argument('--label', default='realtext-baseline')
    p.add_argument('--sizes', default='32768,65536')
    p.add_argument('--families', default='code,docs')
    p.add_argument('--seed', type=int, default=20261205)
    p.add_argument('--reps', type=int, default=3)
    p.add_argument('--env', action='append', default=[])
    p.add_argument('--io-stats', action='store_true')
    p.add_argument('--timeline', action='store_true')
    p.add_argument('--bulk-micro', action='store_true')
    p.add_argument('--wmma-probe', type=Path, help='Previously compiled isolated cycle-counter probe under the investigation micro directory')
    a = p.parse_args()
    for name in (a.bundle, a.label):
        if not re.fullmatch(r'[a-zA-Z0-9_-]+', name):
            raise ValueError('Use a literal label/bundle')
    for value in a.env:
        if not re.fullmatch(r'TF_DS_[A-Z0-9_]+=[a-zA-Z0-9_-]+', value):
            raise ValueError('Only literal TF_DS_* experimental environment values are supported')
    sizes = [int(x) for x in a.sizes.split(',')]
    families = a.families.split(',')
    manifest = json.loads((W/'benchmarks/realtext-v1/manifest.json').read_text())
    for family in families:
        for size in sizes:
            fixture = next(r for r in manifest['records'] if r['family'] == family and r['seed'] == a.seed and r['tokens'] == size)
            if hashlib.sha256(Path(fixture['path']).read_bytes()).hexdigest() != fixture['sha256']:
                raise RuntimeError('Fixture content changed')
    commit = identity()
    deploy = W/'deploy'/a.bundle
    deployed = json.loads((deploy/'DEPLOY.json').read_text())
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    rid = 'dma-' + stamp + '-' + a.label
    extra = a.env + (['TF_DS_PREFILL_IO_STATS=1'] if a.io_stats or a.timeline else [])
    results = []
    with Window(rid) as window:
        if a.wmma_probe:
            probe = a.wmma_probe.resolve()
            if not probe.is_relative_to(W/'micro') or not probe.is_file():
                raise ValueError('Use an isolated investigation micro binary')
            remote = 'tfp/prefill-optimization/micro/'+rid
            window.run(['ssh', 'node0', 'mkdir', '-p', remote], 'probe-dir', 15)
            window.run(['scp', '-q', str(probe), 'node0:'+remote+'/probe'], 'probe-copy', 15)
            window.run(['timeout', '25', 'flock', '-w', '10', '/var/tmp/halo-gpu.lock', str(probe)], 'wmma-andromeda', 30)
            window.run(['ssh', 'node0', 'timeout', '25', 'flock', '-w', '10', '/var/tmp/halo-gpu.lock', remote+'/probe'], 'wmma-vivian', 30)
        if a.bulk_micro:
            prefix = W/'results'/(rid+'-bulk-micro')
            window.run([sys.executable, str(SOURCE/'tools/dsv41-hip/bulk_research.py'), 'collective-pair',
                        '--bundle', a.bundle, '--modes', 'rdma_dmabuf', '--bulk-progress', 'worker',
                        '--inflight', '2', '--schedule', 'oldest_first', '--chunk-mib', '4', '--window', '4',
                        '--signal-every', '1', '--reps', '20', '--warmups', '5', '--inplace', '--prefix', str(prefix)],
                       'bulk-micro', 150, minimum=450)
        baseline = json.loads(window.path.read_text())['recovery_config']
        config = W/'config'/(rid+'.conf')
        config.write_text(private_config(baseline, a.bundle, rid, extra, a.timeline))
        config.chmod(0o600)
        window.run(['scp', '-q', str(config), 'node0:tfp/prefill-optimization/config/'], 'config-copy', 30)
        window.sample(rid)
        window.start(config, rid)
        sys.path.insert(0, str(W/'scripts'))
        from calibrate_clocks import calibrate
        (W/'profiles'/(rid+'-clock.json')).write_text(json.dumps(calibrate(), indent=2))
        # Separate first-after-start warmup from the measured series. KV caches stay disabled.
        cases = [('warmup', 'code', '4096', 1)] + [(f'{family}-{size}', family, str(size), a.reps) for size in sizes for family in families]
        for case, family, size, reps in cases:
            out = W/'results'/(rid+'-'+case+'.jsonl')
            command = [sys.executable, str(W/'scripts/prefill_bench.py'), '--url', 'http://192.168.100.79:8181',
                       '--inputs', str(W/'benchmarks/realtext-v1'/family/str(a.seed)), '--sizes', size,
                       '--reps', str(reps), '--max-tokens', '64', '--label', a.label, '--output', str(out)]
            # Conservative prediction avoids starting long jobs that cannot fit the work budget.
            estimate = reps * (int(size)/900 + 5) + 30
            window.run(command, 'measure-'+case, estimate, minimum=estimate+45)
            rows = [json.loads(line) for line in out.read_text().splitlines()]
            for row in rows:
                row.update(resource_run=rid, source_commit=deployed['commit'], controller_commit=commit,
                           config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                           corpus_family=family, corpus_seed=a.seed, warmup=case == 'warmup',
                           diagnostic=a.io_stats or a.timeline, experimental_env=extra, baseline='DMA-on 6f2c542')
            out.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            results.append(str(out))
        (W/'profiles'/(rid+'-clock-end.json')).write_text(json.dumps(calibrate(), indent=2))
        if a.timeline:
            import time
            (W/'profiles'/(rid+'-trace-cutoff.json')).write_text(json.dumps(dict(local_monotonic_ns=time.monotonic_ns())))
            flush = ('import json;from pathlib import Path;from prefill_bench import run;'
                     'p=Path.home()/"tfp/prefill-optimization/benchmarks/realtext-v1/code/20261205/4096.json";'
                     'print(json.dumps(run("http://192.168.100.79:8181",json.loads(p.read_text())[:128],"trace-flush",max_tokens=1)))')
            env = os.environ.copy()
            env['PYTHONPATH'] = str(W/'scripts')
            window.run([sys.executable, '-c', flush], 'trace-flush', 30, env=env)
            window.run([sys.executable, str(SOURCE/'tools/dsv41-hip/profile_stop.py'), rid], 'profiler-finalize', 30)
        window.stop(config, rid)
        window.run(['scp', '-q', f'node0:tfp/prefill-optimization/runs/{rid}/rank0.log',
                    str(W/'profiles'/(rid+'-rank0.log'))], 'rank0-log', 30)
        (W/'profiles'/(rid+'-rank1.log')).write_bytes((W/'runs'/rid/'rank1.log').read_bytes())
        if a.timeline:
            window.run(['scp', '-qr', f'node0:tfp/prefill-optimization/profiles/{rid}/rank0',
                        str(W/'profiles'/rid)+'/'], 'gpu-trace-copy', 60)
            window.run(['scp', '-q', f'node0:tfp/prefill-optimization/profiles/{rid}-rank0.bin',
                        str(W/'profiles'/(rid+'-rank0.bin'))], 'host-trace-copy', 30)
        (W/'results'/(rid+'-identity.json')).write_text(json.dumps(dict(run=rid, bundle=deployed,
            controller_commit=commit, manifest_sha256=hashlib.sha256((W/'benchmarks/realtext-v1/manifest.json').read_bytes()).hexdigest(),
            benchmark_sha256=hashlib.sha256((W/'scripts/prefill_bench.py').read_bytes()).hexdigest(), results=results), indent=2))
    print(json.dumps(dict(run=rid, results=results, restored=True)), flush=True)


if __name__ == '__main__':
    main()
