#!/usr/bin/env python3
"""Attribute one-second resource samples to measured request prefill intervals."""
import json
import argparse
from pathlib import Path
import statistics

W = Path.home() / 'tfp/prefill-optimization'
p = argparse.ArgumentParser()
p.add_argument('--run-prefix', default='research-')
a = p.parse_args()


def counters(text):
    return {p[0]: int(p[1]) for line in text.splitlines() if len(p := line.split()) == 2 and p[1].isdigit()}


def disk(text):
    # Whole NVMe devices only; sectors_read/written use 512-byte units.
    return {p[2]: {'read': int(p[5])*512, 'write': int(p[9])*512}
            for line in text.splitlines() if len(p := line.split()) >= 14
            and p[2].startswith('nvme') and 'p' not in p[2]}


def tcp(text):
    lines = text.splitlines()
    for i, line in enumerate(lines[:-1]):
        if line.startswith('Tcp:') and lines[i+1].startswith('Tcp:'):
            return dict(zip(line.split()[1:], map(int, lines[i+1].split()[1:])))
    return {}


def delta_rates(samples, field):
    rates = []
    for a, b in zip(samples, samples[1:]):
        dt = (b['wall_ns']-a['wall_ns'])/1e9
        if dt > 0:
            rates.append(field(a, b, dt))
    return rates


rows = []
for result in sorted((W / 'results').glob(a.run_prefix+'*.jsonl')):
    requests = [json.loads(l) for l in result.read_text().splitlines()]
    requests = [r for r in requests if 'engine_prefill_tps' in r]
    for host in ('andromeda', 'vivian'):
        for r in requests:
            run = r.get('resource_run', result.stem)
            state = W/'receipts'/(run+'-window.json')
            if state.exists() and not json.loads(state.read_text()).get('restored'):
                continue
            path = W/'profiles'/(run+'-'+host+'.jsonl')
            if not path.exists():
                continue
            samples = [json.loads(l) for l in path.read_text().splitlines()]
            # Earlier client versions recorded request end only; disclose reconstruction.
            start = r.get('wall_start_ns', int((r['wall_time']-r['wall_seconds'])*1e9))
            end = start + int(r['ttft_seconds']*1e9)
            ss = [s for s in samples if start <= s['wall_ns'] <= end]
            if len(ss) < 2:
                continue
            def gpu_values(key):
                return [float(g[key]) for s in ss for g in s['gpu'].values() if g.get(key) is not None]
            busy = gpu_values('gpu_busy_percent')
            clocks = [int(g['hwmon']['freq1_input'])/1e6 for s in ss for g in s['gpu'].values()
                      if g.get('hwmon', {}).get('freq1_input') is not None]
            temperatures = [int(g['hwmon']['temp1_input'])/1000 for s in ss for g in s['gpu'].values()
                            if g.get('hwmon', {}).get('temp1_input') is not None]
            first, last = ss[0], ss[-1]
            process_io = {}
            for pid, entry in last.get('process_io', {}).items():
                initial = first.get('process_io', {}).get(pid, {})
                aa = counters((initial.get('io') or '').replace(':',''))
                bb = counters((entry.get('io') or '').replace(':',''))
                if aa and bb:
                    change = {k:bb[k]-aa.get(k,bb[k]) for k in bb}
                    change['comm'] = entry['comm']
                    change['physical_read_to_logical_read_ratio'] = change['read_bytes']/change['rchar'] if change['rchar'] else None
                    process_io[pid] = change
            va, vb = counters(first['vmstat']), counters(last['vmstat'])
            da, db = disk(first['diskstats']), disk(last['diskstats'])
            errors = {}
            for dev, cs in last['rdma'].items():
                if not dev.startswith(('rocep195s0', 'rocep197s0')):
                    continue
                for key, value in cs.items():
                    change = value-first['rdma'].get(dev, {}).get(key,value)
                    if change and any(k in key for k in ('err','retry','discard','drop','retrans')):
                        errors[dev+'/'+key] = change
            def rdma(a,b,dt):
                def data(s):
                    return sum(v for dev,cs in s['rdma'].items()
                               if dev in ('rocep195s0','rocep197s0')
                               for k,v in cs.items() if k in ('counters/port_xmit_data','counters/port_rcv_data'))
                return (data(b)-data(a))*32/dt/1e9
            def cpu(a,b,dt):
                aa=list(map(int,a['cpu_stat'].splitlines()[0].split()[1:9]))
                bb=list(map(int,b['cpu_stat'].splitlines()[0].split()[1:9]))
                dif=[y-x for x,y in zip(aa,bb)]; total=sum(dif)
                return 100*(total-dif[3]-dif[4])/total if total else 0
            rates=delta_rates(ss,rdma)
            network_rates = []
            if first.get('netdev') and last.get('netdev'):
                def netdev(a,b,dt):
                    return sum(int(v.get(k,0))-int(a['netdev'].get(dev,{}).get(k,v.get(k,0)))
                               for dev,v in b['netdev'].items() for k in ('rx_bytes','tx_bytes'))*8/dt/1e9
                network_rates=delta_rates(ss,netdev)
            ta,tb=tcp(first.get('snmp','')),tcp(last.get('snmp',''))
            rows.append({'run':result.stem,'label':r['label'],'tokens':r['prompt_tokens'],'rep':r['repetition'],
                'host':host,'diagnostic':r.get('diagnostic',False),'resource_run':run,'prefill_tps':r['engine_prefill_tps'],'samples':len(ss),
                'start_reconstructed':'wall_start_ns' not in r,
                'mem_available_min_gib':min(s['memory']['MemAvailable'] for s in ss)/2**30,
                'gpu_busy_mean':statistics.mean(busy) if busy else None,
                'gfx_clock_mean_mhz':statistics.mean(clocks) if clocks else None,
                'temp_max_c':max(temperatures) if temperatures else None,
                'cpu_busy_mean_percent':statistics.mean(delta_rates(ss,cpu)),
                'swapin_pages':vb.get('pswpin',0)-va.get('pswpin',0),
                'swapout_pages':vb.get('pswpout',0)-va.get('pswpout',0),
                'major_faults':vb.get('pgmajfault',0)-va.get('pgmajfault',0),
                'disk_read_bytes':{d:db[d]['read']-da.get(d,db[d])['read'] for d in db},
                'process_io_deltas':process_io,
                'rdma_tx_mean_gbps':statistics.mean(delta_rates(ss,lambda a,b,dt:sum(cs.get('counters/port_xmit_data',0)-a['rdma'].get(dev,{}).get('counters/port_xmit_data',cs.get('counters/port_xmit_data',0))for dev,cs in b['rdma'].items()if dev in ('rocep195s0','rocep197s0'))*32/dt/1e9)),
                'rdma_rx_mean_gbps':statistics.mean(delta_rates(ss,lambda a,b,dt:sum(cs.get('counters/port_rcv_data',0)-a['rdma'].get(dev,{}).get('counters/port_rcv_data',cs.get('counters/port_rcv_data',0))for dev,cs in b['rdma'].items()if dev in ('rocep195s0','rocep197s0'))*32/dt/1e9)),
                'rdma_bidir_mean_gbps':statistics.mean(rates),'rdma_bidir_peak_gbps':max(rates),
                'mellanox_netdev_bidir_mean_gbps':statistics.mean(network_rates) if network_rates else None,
                'mellanox_netdev_bidir_peak_gbps':max(network_rates) if network_rates else None,
                'tcp_retrans_segs_host_delta':tb.get('RetransSegs',0)-ta.get('RetransSegs',0),
                'rdma_error_deltas':errors})
(W / 'results/research-resource-summary.json').write_text(json.dumps(rows,indent=2))
print(json.dumps({'requests_hosts':len(rows),'new_error_rows':sum(bool(r['rdma_error_deltas']) for r in rows),
                  'min_mem_gib':min((r['mem_available_min_gib'] for r in rows),default=None)}))
