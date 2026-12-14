#!/usr/bin/env python3
"""Summarize completed matched bulk trials; retain individual requests and sampled-counter limits."""
import argparse
import csv
import json
from pathlib import Path
import statistics

from research_window import W


def physical_reads(sample):
    return sum(int(line.split(':')[1]) for proc in sample['process_io'].values() if proc['io']
               for line in proc['io'].splitlines() if line.startswith('read_bytes:'))


def summarize(run):
    rows, groups = [], {}
    expected = {}
    state = json.loads((W / 'receipts' / (run + '-window.json')).read_text())
    assert state['restored'] and state['finished'] and state.get('work_error') is None
    sample_cache = {host: [json.loads(line) for line in (W / 'profiles' / (run + '-' + host + '.jsonl')).read_text().splitlines()]
                    for host in ('andromeda', 'vivian')}
    for mode in ('legacy', 'rdma_dma', 'rdma_dmabuf'):
        path = W / 'results' / (run + '-' + mode + '.jsonl')
        if not path.exists():
            continue
        requests = [json.loads(line) for line in path.read_text().splitlines()]
        for row in requests:
            assert row['cached_tokens'] == 0 and row['uncached_tokens'] == row['prompt_tokens']
            key = row['prompt_tokens']
            identity = (row['input_sha256'], row['token_ids_sha256'])
            if key in expected:
                assert expected[key] == identity, (mode, key)
            expected[key] = identity
            item = dict(mode=mode, tokens=key, repetition=row['repetition'], engine_tps=row['engine_prefill_tps'],
                        engine_s=row['engine_prefill_seconds'], ttft_s=row['ttft_seconds'],
                        decode_tps=row['extras']['tensorfold']['tokens_per_second'],
                        source_commit=row.get('source_commit'), token_ids_sha256=row['token_ids_sha256'], samples={})
            for host in ('andromeda', 'vivian'):
                samples = sample_cache[host]
                start = row['wall_start_ns']
                end = start + int(row['ttft_seconds'] * 1e9)
                a = min(samples, key=lambda x: abs(x['wall_ns'] - start))
                b = min(samples, key=lambda x: abs(x['wall_ns'] - end))
                active = [s for s in samples if start <= s['wall_ns'] <= end]
                if not active:
                    continue
                dt = (b['wall_ns'] - a['wall_ns']) / 1e9
                device = 'rocep195s0' if host == 'andromeda' else 'rocep197s0'
                ac, bc = a['rdma'][device], b['rdma'][device]
                deltas = {key: bc[key] - value for key, value in ac.items() if key in bc}
                item['samples'][host] = dict(
                    sample_seconds=dt, physical_process_read_bytes=physical_reads(b) - physical_reads(a),
                    min_available_gib=min(s['memory']['MemAvailable'] for s in active) / 2**30,
                    gpu_busy_mean=statistics.mean(float(s['gpu']['card0']['gpu_busy_percent']) for s in active),
                    tx_gbps=deltas['counters/port_xmit_data'] * 32 / dt / 1e9,
                    rx_gbps=deltas['counters/port_rcv_data'] * 32 / dt / 1e9,
                    rdma_counter_deltas=deltas)
            rows.append(item)
            groups.setdefault((mode, key), []).append(item)
    summaries = []
    for (mode, tokens), items in groups.items():
        result = dict(mode=mode, tokens=tokens, runs=len(items))
        for key in ('engine_tps', 'engine_s', 'ttft_s', 'decode_tps'):
            values = [item[key] for item in items]
            result[key] = dict(median=statistics.median(values), min=min(values), max=max(values))
        baseline = groups.get(('legacy', tokens))
        if baseline:
            result['engine_gain_percent'] = 100 * (result['engine_tps']['median'] / statistics.median(r['engine_tps'] for r in baseline) - 1)
            result['decode_gain_percent'] = 100 * (result['decode_tps']['median'] / statistics.median(r['decode_tps'] for r in baseline) - 1)
        summaries.append(result)
    result = dict(run=run, requests=rows, summaries=summaries, exact_generated_tokens_equal=True,
                  limits='Engine-cold means cached_tokens=0. OS filesystem caches are not purged. Counter endpoints use nearest 1s samples and may include up to one interval of adjacent work. Read bytes are whole engine process physical I/O, not uniquely attributed to Engram. Host/communication/GPU times may overlap; do not add nested durations. Decode values are per-request 64-output-token tests, not aggregate concurrency throughput.')
    # Cache controllers have their own run-summary.json; keep the performance analysis separate.
    (W / 'results' / (run + '-performance-summary.json')).write_text(json.dumps(result, indent=2) + '\n')
    with (W / 'results' / (run + '-requests.csv')).open('w') as file:
        keys = [key for key in rows[0] if key != 'samples']
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows({key: row[key] for key in keys} for row in rows)
    return summaries


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    print(json.dumps(summarize(parser.parse_args().run), indent=2))
