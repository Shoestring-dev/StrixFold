#!/usr/bin/env python3
"""Read existing two-rank traces; quantify matched producer skew without summing overlapped phases."""
import argparse
import json
from pathlib import Path
import statistics
import struct
from timeline_intervals import duration

W = Path.home()/'tfp/prefill-optimization'


def analyze(run):
    c, e = [json.loads((W/'profiles'/f'{run}-{name}.json').read_text()) for name in ('clock', 'clock-end')]
    x0, y0 = c['local_midpoint_monotonic_ns'], c['monotonic_ns']
    x1, y1 = e['local_midpoint_monotonic_ns'], e['monotonic_ns']
    wall = c['local_wall_ns']-c['local_monotonic_ns']
    ranks = []
    for rank in (0, 1):
        body = (W/'profiles'/f'{run}-rank{rank}.bin').read_bytes()
        assert body[:8] == b'TFPT0001' and (len(body)-8)%48 == 0
        direct, events = set(), {}
        for ns, seq, size, value, site, part, r, kind in struct.iter_unpack('<QQQQIIII', body[8:]):
            assert rank == r
            key = (seq, site)
            if kind == 17:
                direct.add(key)
            if kind in (10, 18, 19, 20, 21, 22, 23):
                at = ns if rank == 1 else x0+(ns-y0)*(x1-x0)//(y1-y0)
                # Per-part events may repeat; retain first readiness, last completion.
                previous = events.setdefault(key, {}).get(kind)
                events[key][kind] = at if previous is None else (min(previous, at) if kind in (10, 18, 19) else max(previous, at))
        ranks.append({k: v for k, v in events.items() if k in direct})
    requests = []
    for p in sorted((W/'results').glob(run+'-*.jsonl')):
        for line in p.read_text().splitlines():
            row = json.loads(line)
            if row.get('warmup'):
                continue
            finish = row['wall_start_ns']-wall+int(row['ttft_seconds']*1e9)
            begin = finish-int(row['engine_prefill_seconds']*1e9)
            pairs = [(a, ranks[1][k]) for k, a in ranks[0].items()
                     if k in ranks[1] and 10 in a and 10 in ranks[1][k]
                     and begin <= max(a[10], ranks[1][k][10]) <= finish]
            skews = [abs(a[10]-b[10]) for a, b in pairs]
            intervals = [(min(a[10], b[10]), max(a[10], b[10])) for a, b in pairs]
            requests.append(dict(tokens=row['prompt_tokens'], family=row.get('corpus_family'),
                prefill_seconds=row['engine_prefill_seconds'], matched_bulk_producers=len(pairs),
                producer_skew_sum_seconds=sum(skews)/1e9, producer_skew_union_seconds=duration(intervals),
                producer_skew_median_us=statistics.median(skews)/1000,
                producer_skew_max_ms=max(skews)/1e6,
                first_ready_rank0=sum(a[10]<b[10] for a,b in pairs),
                rank0_rx_last=sum(a.get(22,0)>a.get(21,0) for a,b in pairs),
                rank1_rx_last=sum(b.get(22,0)>b.get(21,0) for a,b in pairs)))
    return dict(run=run, requests=requests, clock_rtt_ns=[c['roundtrip_ns'],e['roundtrip_ns']],
                limits='Skew is an opportunity diagnostic, not a predicted gain. Per-call sums may overlap; readiness observation includes worker polling and two-host clock uncertainty. Early RX cannot remove producer computation.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('run'); a = p.parse_args()
    report = analyze(a.run)
    (W/'results'/f'{a.run}-ready-skew.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
