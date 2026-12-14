#!/usr/bin/env python3
"""Pair raw rank samples, exclude warmups, and rank geometry using measured payloads."""
import argparse
import collections
import json
import math
import statistics
from pathlib import Path

from research_window import W


def stats(values):
    values = sorted(values)
    if not values or any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError('Invalid timing samples')
    def percentile(p):
        at = (len(values)-1)*p
        lo = int(at)
        return values[lo]+(values[min(lo+1, len(values)-1)]-values[lo])*(at-lo)
    return dict(n=len(values), median=statistics.median(values), min=values[0], max=values[-1],
                p95=percentile(.95), p99=percentile(.99))


def summarize(runs):
    groups = []
    for run in runs:
        state = json.loads((W/'receipts'/f'{run}-window.json').read_text())
        if not state.get('finished') or not state.get('restored') or state.get('work_error'):
            raise ValueError('Only successful recovered windows may be ranked')
        identity = json.loads((W/'results'/f'{run}-identity.json').read_text())
        for measurement in identity['measurements']:
            ranks = []
            for rank in (0, 1):
                path = Path(measurement['prefix']+f'-rank{rank}.samples.jsonl')
                rows = [json.loads(x) for x in path.read_text().splitlines()]
                if not rows or any(r['rank'] != rank or r['inplace'] != measurement['inplace'] or
                                   r['runtime_commit'] != identity['bundle']['commit'] for r in rows):
                    raise ValueError('Sample identity mismatch')
                for row in rows:
                    for key in ('mode','chunk_mib','window','inflight','signal_every','schedule'):
                        if key in measurement and row.get(key)!=measurement[key]:raise ValueError('Changed sample settings: '+key)
                    if 'progress'in measurement and row.get('bulk_progress')!=measurement['progress']:raise ValueError('Changed progress mode')
                by = {}
                for r in rows:
                    if r['warmup']:
                        continue
                    key = (r['bytes'], r['iteration'])
                    if key in by:
                        raise ValueError('Duplicate measured iteration')
                    by[key] = r
                ranks.append(by)
            if ranks[0].keys() != ranks[1].keys():
                raise ValueError('Missing paired rank iteration')
            sizes = collections.defaultdict(list)
            for key, a in ranks[0].items():
                b = ranks[1][key]
                sizes[key[0]].append(dict(consumer_ns=max(a['consumer_ns'], b['consumer_ns']),
                                         host_ns=max(a['host_ns'], b['host_ns']),
                                         cpu_ns=a['cpu_ns']+b['cpu_ns']))
            groups.append(dict(run=run, commit=identity['bundle']['commit'], **measurement,
                               sizes={str(n): {k: stats([r[k] for r in rows]) for k in rows[0]}
                                      for n, rows in sizes.items()}))
    return groups


def rank(groups, profile_run):
    profile = json.loads((W/'results'/f'{profile_run}-pipeline.json').read_text())
    weights = collections.Counter()
    for req in profile['requests']:
        weights.update({int(n): count for n, count in req['bulk_payload_histogram_rank0'].items()})
    if not weights:
        raise ValueError('No measured bulk payload histogram')
    rankings = []
    for inplace in (False, True):
        rows = [r for r in groups if r['inplace'] == inplace and r['mode'] == 'rdma_dmabuf']
        baseline = [r for r in rows if r['chunk_mib'] == 4 and r['window'] == 4]
        if len(baseline) != 1:
            raise ValueError('Need one same-build direct 4MiB/window4 baseline per layout')
        baseline = baseline[0]
        for r in rows:
            if r['commit'] != baseline['commit']:
                raise ValueError('Never compare geometry across builds')
            # Unmeasured sizes are excluded, never silently interpolated. Report coverage.
            exact = [n for n in weights if str(n) in r['sizes'] and str(n) in baseline['sizes']]
            old = sum(weights[n]*baseline['sizes'][str(n)]['consumer_ns']['median'] for n in exact)
            new = sum(weights[n]*r['sizes'][str(n)]['consumer_ns']['median'] for n in exact)
            tail = max((r['sizes'][str(n)]['consumer_ns']['p99']/baseline['sizes'][str(n)]['consumer_ns']['p99']-1
                        for n in exact), default=float('inf'))
            gain = 100*(old/new-1) if new else None
            rankings.append(dict(mode=r['mode'], inplace=inplace, chunk_mib=r['chunk_mib'], window=r['window'],
                                 weighted_collective_gain_percent=gain, worst_p99_increase_percent=100*tail,
                                 eligible=gain is not None and gain >= 1 and tail <= .05,
                                 exact_calls=sum(weights[n] for n in exact), total_calls=sum(weights.values()),
                                 unmeasured_sizes=[n for n in weights if n not in exact]))
    return rankings


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+')
    p.add_argument('--profile-run')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    groups = summarize(a.runs)
    result = dict(groups=groups, limits='Warmups excluded. Each iteration uses the slower rank wall time and summed '
                  'process CPU time. p99 uses linear interpolation of finite samples, not a guaranteed bound. '
                  'Microbenchmarks are not engine throughput. Payload ranking uses exact size matches only.')
    if a.profile_run:
        result['rankings'] = rank(groups, a.profile_run)
    with a.output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps(dict(output=str(a.output), groups=len(groups), rankings=result.get('rankings'))))


if __name__ == '__main__':
    main()
