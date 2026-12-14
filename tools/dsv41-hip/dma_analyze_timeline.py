#!/usr/bin/env python3
"""Align both GPUs, CPU lookup joins and bulk events; report unions rather than summed phases."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import struct
from timeline_intervals import category, merge, duration, intersection, complement

W = Path.home()/'tfp/prefill-optimization'


def analyze(run):
    clock = json.loads((W/'profiles'/(run+'-clock.json')).read_text())
    end = json.loads((W/'profiles'/(run+'-clock-end.json')).read_text())
    x0, y0 = clock['local_midpoint_monotonic_ns'], clock['monotonic_ns']
    x1, y1 = end['local_midpoint_monotonic_ns'], end['monotonic_ns']
    def local(ns, rank):
        return ns if rank == 1 else x0 + (ns-y0)*(x1-x0)//(y1-y0)
    wall_offset = clock['local_wall_ns']-clock['local_monotonic_ns']
    records = {}
    for rank in (0, 1):
        root = W/'profiles'/run/f'rank{rank}'
        gpu = []
        for path in root.rglob('*kernel_trace.csv'):
            for row in csv.DictReader(path.open()):
                gpu.append((local(int(row['Start_Timestamp']), rank), local(int(row['End_Timestamp']), rank), row['Kernel_Name']))
        copies = []
        for path in root.rglob('*memory_copy_trace.csv'):
            for row in csv.DictReader(path.open()):
                copies.append((local(int(row['Start_Timestamp']), rank), local(int(row['End_Timestamp']), rank)))
        if not gpu:
            raise RuntimeError(f'Missing finalized GPU trace for rank{rank}')
        joins, reads = [], []
        for line in (W/'profiles'/f'{run}-rank{rank}.log').read_text().splitlines():
            if 'prefill_io ' not in line:
                continue
            fields = {k: int(v) for k, v in re.findall(r'(\w+)=(\d+)', line)}
            interval = (local(fields['begin_ns'], rank), local(fields['end_ns'], rank))
            if 'prefill_io join ' in line:
                joins.append(interval)
            elif 'prefill_io read ' in line:
                reads.append(interval)
        body = (W/'profiles'/f'{run}-rank{rank}.bin').read_bytes()
        if body[:8] != b'TFPT0001' or (len(body)-8)%48:
            raise RuntimeError('Malformed or truncated host trace')
        events = [dict(ns=local(ns, rank), seq=seq, bytes=size, value=value, site=site, part=part, rank=r, kind=kind)
                  for ns, seq, size, value, site, part, r, kind in struct.iter_unpack('<QQQQIIII', body[8:])]
        records[rank] = dict(gpu=gpu, copies=copies, joins=joins, reads=reads, events=events)
    requests = []
    for path in sorted((W/'results').glob(run+'-*.jsonl')):
        for line in path.read_text().splitlines():
            request = json.loads(line)
            if request.get('warmup'):
                continue
            finish = request['wall_start_ns']-wall_offset+int(request['ttft_seconds']*1e9)
            begin = finish-int(request['engine_prefill_seconds']*1e9)
            bounds = [(begin, finish)]
            per_rank = {}
            for rank, rec in records.items():
                kernels = intersection([(a,b) for a,b,_ in rec['gpu']], bounds)
                copies = intersection(rec['copies'], bounds)
                idle = complement(kernels+copies, begin, finish)
                joins = intersection(rec['joins'], bounds)
                categories = defaultdict(list)
                for a,b,name in rec['gpu']:
                    if b > begin and a < finish:
                        categories[category(name)].append((max(a,begin), min(b,finish)))
                events = [e for e in rec['events'] if begin <= e['ns'] <= finish]
                # Queued-to-producer-ready intervals are an upper bound, not a promise of removable latency.
                producer = {}
                waits = []
                for event in events:
                    if event['kind'] == 17:  # bulk_direct marks a GPU producer fence queued on this stream
                        producer[(event['seq'],event['site'])] = event['ns']
                    if event['kind'] == 10 and (event['seq'],event['site']) in producer:
                        waits.append((producer[(event['seq'],event['site'])],event['ns']))
                per_rank[rank] = dict(kernel_union_seconds=duration(kernels), copy_union_seconds=duration(copies),
                    kernel_and_copy_union_seconds=duration(kernels+copies), idle_seconds=duration(idle),
                    category_union_seconds={k:duration(v) for k,v in categories.items()},
                    engram_join_union_seconds=duration(joins), engram_read_hash_decode_union_seconds=duration(intersection(rec['reads'],bounds)),
                    idle_during_own_engram_join_seconds=duration(intersection(idle,joins)),
                    idle_during_peer_engram_join_seconds=duration(intersection(idle,records[1-rank]['joins'])),
                    producer_wait_union_seconds=duration(waits),
                    idle_during_producer_wait_seconds=duration(intersection(idle,waits)),
                    tcp_fallback_events=sum(e['kind']==8 for e in events), bulk_direct_events=sum(e['kind']==17 for e in events),
                    bulk_payload_bytes=sum(e['bytes'] for e in events if e['kind']==17))
            requests.append(dict(result_file=path.name, prompt_tokens=request['prompt_tokens'], family=request.get('corpus_family'),
                repetition=request['repetition'], engine_prefill_seconds=request['engine_prefill_seconds'], ttft_seconds=request['ttft_seconds'], ranks=per_rank))
    return dict(schema='strixfold-dual-gpu-attribution/1', run=run, requests=requests,
                clock_rtt_ns=[clock['roundtrip_ns'],end['roundtrip_ns']],
                clock_drift_ns=(y1-x1)-(y0-x0),
                limits=['Per-rank unions and overlapping diagnostic intervals must not be added into a critical path.',
                        'Kernel durations include stalls, including waits inside collective consumer kernels.',
                        'Client first-content boundary includes small SSE delay; timestamps use linear two-host clock calibration.',
                        'An idle/lookup intersection is evidence of co-occurrence, not an independent causal proof.',
                        'Queued producer intervals can contain useful GPU computation and do not directly predict early-RX benefit.'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run')
    a = p.parse_args()
    result = analyze(a.run)
    out = W/'results'/(a.run+'-attribution.json')
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
