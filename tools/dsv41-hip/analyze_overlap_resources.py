#!/usr/bin/env python3
"""Join completed matched requests to bounded passive resource samples."""
import argparse
import json
from pathlib import Path
import re
import statistics

from research_window import W


def fields(text):
    return dict(line.split(None, 1) for line in (text or '').splitlines() if ' ' in line)


def physical_reads(sample):
    return sum(int(fields(p['io']).get('read_bytes:', 0)) for p in sample['process_io'].values())


def cpu_ticks(sample):
    return [int(x) for x in sample['cpu_stat'].splitlines()[0].split()[1:9]]


def proc_ticks(sample):
    out = {}
    for pid, p in sample['process_io'].items():
        if not p['stat']:
            continue
        f = p['stat'].rsplit(')', 1)[1].split()
        out[(pid, f[19])] = int(f[11])+int(f[12])
    return out


def summarize(runs):
    out = []
    for run in runs:
        state = json.loads((W/'receipts'/f'{run}-window.json').read_text())
        if not state.get('restored') or not state.get('finished') or state.get('work_error'):
            raise ValueError('Only recovered successful windows')
        identity = json.loads((W/'results'/f'{run}-identity.json').read_text())
        samples = {host: [json.loads(x) for x in (W/'profiles'/f'{run}-{host}.jsonl').read_text().splitlines()]
                   for host in ('andromeda', 'vivian')}
        for block in identity['blocks']:
            for row in map(json.loads, Path(block['results']).read_text().splitlines()):
                start = row['wall_start_ns']
                end = start+int(row['ttft_seconds']*1e9)
                item = dict(run=run, preset=row['preset'], tokens=row['prompt_tokens'], warmup=row['warmup'],
                            repetition=row['repetition'], active_device_bytes=row['health_before']['memory']['active'], hosts={})
                for host, series in samples.items():
                    active = [s for s in series if start <= s['wall_ns'] <= end]
                    a = min(series, key=lambda s: abs(s['wall_ns']-start))
                    b = min(series, key=lambda s: abs(s['wall_ns']-end))
                    dt = (b['wall_ns']-a['wall_ns'])/1e9
                    if not active or dt <= 0:
                        raise ValueError('Missing active samples')
                    device = 'rocep195s0' if host == 'andromeda' else 'rocep197s0'
                    ac, bc = a['rdma'][device], b['rdma'][device]
                    delta = {k: bc[k]-v for k, v in ac.items() if k in bc}
                    error_delta = {k: v for k, v in delta.items() if v and re.search(r'err|discard|retry|timeout|nak|out_of_buffer', k)}
                    gpu = [s['gpu']['card0'] for s in active]
                    def hwmon(name, divisor):
                        values = [float(g['hwmon'][name])/divisor for g in gpu if g['hwmon'].get(name) is not None]
                        return dict(median=statistics.median(values), min=min(values), max=max(values)) if values else None
                    at, bt = cpu_ticks(a), cpu_ticks(b)
                    dc = [y-x for x, y in zip(at, bt)]
                    ap, bp = proc_ticks(a), proc_ticks(b)
                    common = ap.keys() & bp.keys()
                    avm, bvm = fields(a['vmstat']), fields(b['vmstat'])
                    item['hosts'][host] = dict(
                        sample_seconds=dt, min_available_gib=min(s['memory']['MemAvailable'] for s in active)/2**30,
                        gpu_busy_mean=statistics.mean(float(g['gpu_busy_percent']) for g in gpu),
                        gpu_clock_mhz=hwmon('freq1_input', 1e6), gpu_temperature_c=hwmon('temp1_input', 1e3),
                        gpu_power_w=hwmon('power1_average', 1e6),
                        max_gtt_bytes=max(int(g['mem_info_gtt_used']) for g in gpu),
                        max_vram_bytes=max(int(g['mem_info_vram_used']) for g in gpu),
                        tx_gbps=delta['counters/port_xmit_data']*32/dt/1e9,
                        rx_gbps=delta['counters/port_rcv_data']*32/dt/1e9,
                        nonzero_rdma_error_counter_deltas=error_delta,
                        physical_process_read_bytes=physical_reads(b)-physical_reads(a),
                        cpu_nonidle_percent=100*(1-(dc[3]+dc[4])/sum(dc)) if sum(dc) else None,
                        process_cpu_ticks=sum(bp[k]-ap[k] for k in common),
                        swap_in_pages=int(bvm['pswpin'])-int(avm['pswpin']),
                        swap_out_pages=int(bvm['pswpout'])-int(avm['pswpout']))
                out.append(item)
    return dict(requests=out, limits='Nearest 1s samples may include adjacent work. Port counters and CPU/swap metrics '
                'are host-wide. Physical process reads are not uniquely Engram. Device memory, GTT/VRAM and host '
                'RSS may overlap on UMA and must not be added. Warmups are retained and explicitly marked.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = summarize(a.runs)
    with a.output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps(dict(output=str(a.output), requests=len(result['requests']))))
