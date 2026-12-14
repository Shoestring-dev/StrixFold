#!/usr/bin/env python3
"""Cache-disabled reference, staged prefix extension, direct cross-process disk resume; private cache only."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from research_window import Window, W


def client(phase, output, reference):
    sys.path.insert(0, str(W / 'scripts'))
    from prefill_bench import run
    if output.exists():
        raise FileExistsError(output)
    ids = json.loads((W / 'benchmarks/inputs/16384.json').read_text())
    expected = {r['prompt_tokens']: r['token_ids_sha256'] for r in json.loads(reference.read_text())} if reference else {}
    records = []
    for size in ((16384,) if phase == 'resume' else (8192, 12288, 16384)):
        row = run('http://192.168.100.79:8181', ids[:size], 'bulk-cache-' + phase, max_tokens=64)
        records.append(row)
        output.write_text(json.dumps(records, indent=2))
        assert row['token_ids_sha256'] is not None
        if phase == 'cold':
            assert row['cached_tokens'] == 0
        elif size > 8192:
            assert row['cached_tokens'] > 0
        if expected:
            assert row['token_ids_sha256'] == expected[size]
        print(json.dumps({key: row[key] for key in ('prompt_tokens', 'cached_tokens', 'uncached_tokens', 'token_ids_sha256')}), flush=True)
    # Bounded writer drain allowance; a successful hit after restart is the actual persistence proof.
    time.sleep(3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--producer-poll-us',type=int,choices=(0,10,25,50),default=0)
    parser.add_argument('--bulk-progress',choices=('inline','worker'),default='inline')
    parser.add_argument('--inflight',type=int,choices=(1,2),default=1)
    parser.add_argument('--schedule',choices=('round_robin','oldest_first'),default='round_robin')
    parser.add_argument('--bundle', default='bulk-rdma-v3')
    parser.add_argument('--client', choices=('cold', 'prefix', 'resume'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--measure-bulk', action='store_true', help='Matched final-build legacy/direct32K65K, three uncached repeats each')
    args = parser.parse_args()
    if args.client:
        client(args.client, args.output, args.reference)
        return
    if not all(c.isalnum() or c in '-_' for c in args.bundle):
        raise ValueError('Literal bundle name only')
    if args.inflight==2 and args.bulk_progress!='worker':raise ValueError('Two tickets require worker progress')
    if args.schedule!='round_robin'and args.inflight!=2:raise ValueError('Oldest-first requires two tickets')
    source = W / 'worktree'
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=source, text=True).strip():
        raise RuntimeError('Commit source before experiments')
    identity = json.loads((W / 'deploy' / args.bundle / 'DEPLOY.json').read_text())
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    rid = 'bulk-cache-' + stamp
    cache = '$HOME/tfp/prefill-optimization/cache/' + rid
    with Window(rid) as window:
        window.sample(rid)
        reference = W / 'results' / (rid + '-cold.json')
        phases = [('cold', 'legacy'), ('prefix', 'rdma_dma'), ('resume', 'rdma_dmabuf')]
        if args.measure_bulk:
            phases.insert(0, ('direct-measure', 'rdma_dmabuf'))
        for phase, mode in phases:
            run = rid + '-' + phase
            base = (W / 'config/slots-4352.conf').read_text()
            base += f"\nDEPLOY_DIR='$HOME/tfp/prefill-optimization/deploy/{args.bundle}'\nCOLL_STATS=1\nLOGITS_SHA=1\n"
            if phase not in ('cold', 'direct-measure'):
                base += f"\nPROMPT_CACHE_GIB=1\nPROMPT_DISK_GIB=16\nPROMPT_DISK_DIR='{cache}'\n"
            for rank in (0, 1):
                wrap = f'/usr/bin/env TF_COLL_BULK={mode} TF_COLL_BULK_PROGRESS={args.bulk_progress if mode=="rdma_dmabuf"else"inline"} TF_COLL_BULK_PRODUCER_POLL_US={args.producer_poll_us if mode=="rdma_dmabuf"and args.bulk_progress=="worker"else 0} TF_COLL_BULK_INFLIGHT={args.inflight if mode=="rdma_dmabuf"else 1} TF_COLL_BULK_SCHED={args.schedule if mode=="rdma_dmabuf"and args.inflight==2 else"round_robin"} TF_COLL_BULK_SIGNAL_EVERY=1 TF_COLL_BULK_CHUNK_MIB=4 TF_COLL_BULK_WINDOW=4'
                if rank == 0:
                    wrap += ' /home/vivian/tfp/bin/enable-dashboard.sh'
                base += f'\nWRAP{rank}="{wrap}"\n'
            config = W / 'config' / (run + '.conf')
            config.write_text(base)
            window.run(['scp', '-q', str(config), 'node0:tfp/prefill-optimization/config/'], 'config-' + phase, 30, W)
            window.start(config, run)
            if args.measure_bulk and phase in ('cold', 'direct-measure'):
                output = W / 'results' / (rid + '-' + mode + '.jsonl')
                window.run([sys.executable, str(W / 'scripts/prefill_bench.py'), '--url', 'http://192.168.100.79:8181',
                            '--inputs', str(W / 'benchmarks/inputs'), '--sizes', '32768,65536', '--reps', '3',
                            '--max-tokens', '64', '--label', args.bundle + '-' + mode + '-final', '--output', str(output)],
                           'measure-' + mode, 600, W, minimum=180)
                rows = [json.loads(line) for line in output.read_text().splitlines()]
                for row in rows:
                    assert row['cached_tokens'] == 0
                    row.update(mode=mode, source_commit=identity['commit'], resource_run=rid, diagnostic=False,
                               chunk_mib=4, window=4, bulk_progress=args.bulk_progress if mode=="rdma_dmabuf"else"inline", inflight=args.inflight if mode=="rdma_dmabuf"else 1, schedule=args.schedule if mode=="rdma_dmabuf"and args.inflight==2 else"round_robin", producer_poll_us=args.producer_poll_us if mode=="rdma_dmabuf"and args.bulk_progress=="worker"else 0, config_sha256=hashlib.sha256(config.read_bytes()).hexdigest())
                output.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            if phase != 'direct-measure':
                output = W / 'results' / (rid + '-' + phase + '.json')
                command = [sys.executable, __file__, '--client', phase, '--output', str(output)]
                if phase != 'cold':
                    command += ['--reference', str(reference)]
                window.run(command, 'cache-' + phase, 180, W, minimum=180)
            window.stop(config, run)
            window.run(['scp', '-q', f'node0:tfp/prefill-optimization/runs/{run}/rank0.log',
                        str(W / 'profiles' / (run + '-rank0.log'))], 'log-' + phase, 30, W)
            (W / 'profiles' / (run + '-rank1.log')).write_bytes((W / 'runs' / run / 'rank1.log').read_bytes())
        results = {phase: json.loads((W / 'results' / (rid + '-' + phase + '.json')).read_text()) for phase in ('cold', 'prefix', 'resume')}
        (W / 'results' / (rid + '-summary.json')).write_text(json.dumps(dict(
            passed=True, exact_generated_tokens_equal=True, phases=results, private_cache=cache,
            bundle=json.loads((W / 'deploy' / args.bundle / 'DEPLOY.json').read_text()),
            direct_settings=dict(producer_poll_us=args.producer_poll_us,progress=args.bulk_progress,inflight=args.inflight,schedule=args.schedule,signal_every=1),
            limits='Prefix phase permits both RAM and disk hits; no per-tier metric distinguishes them. Direct resume starts a fresh process, proving persistent cross-mode cache compatibility. Original production caches are untouched.'), indent=2))
    print(json.dumps(dict(run=rid, passed=True, restored=True)), flush=True)


if __name__ == '__main__':
    main()
