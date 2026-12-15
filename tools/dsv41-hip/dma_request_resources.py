#!/usr/bin/env python3
"""Summarize existing per-request JSON and sampled system counters; no live requests or model access."""
import argparse
import json
import os
from pathlib import Path
import statistics

W=Path.home()/'tfp/prefill-optimization'


def pairs(text):
    return {k.removesuffix(':'):int(v)for line in(text or '').splitlines()if len(parts:=line.split())==2 for k,v in[parts]if v.isdecimal()}


def process(s):
    out={}
    for e in s['process_io'].values():
        for k,v in pairs(e.get('io')).items():out[k]=out.get(k,0)+v
    return out


def cpu_ticks(entry):
    fields=(entry.get('stat')or'').rsplit(')',1)
    if len(fields)!=2:return None
    fields=fields[1].split()
    return int(fields[11])+int(fields[12])


def analyze(run):
    requests=[]
    for path in sorted((W/'results').glob(run+'-*.json')):
        r=json.loads(path.read_text())
        if 'engine_prefill_seconds'in r and not r.get('warmup',False):requests.append((path,r))
    result=[]
    for host in ('andromeda','vivian'):
        samples=[json.loads(line)for line in(W/'profiles'/f'{run}-{host}.jsonl').read_text().splitlines()]
        for path,r in requests:
            end=r['wall_start_ns']+int(r['ttft_seconds']*1e9);start=end-int(r['engine_prefill_seconds']*1e9)
            ss=[s for s in samples if start<s['wall_ns']<end]
            if len(ss)<2:continue
            a,b=ss[0],ss[-1];dt=(b['wall_ns']-a['wall_ns'])/1e9
            ia,ib=process(a),process(b);vm_a,vm_b=pairs(a['vmstat']),pairs(b['vmstat'])
            busy=[float(g['gpu_busy_percent'])for s in ss for g in s['gpu'].values()if g.get('gpu_busy_percent')is not None]
            clocks=[int(g['hwmon']['freq1_input'])/1e6 for s in ss for g in s['gpu'].values()if g.get('hwmon',{}).get('freq1_input')]
            cpu_a=list(map(int,a['cpu_stat'].splitlines()[0].split()[1:9]));cpu_b=list(map(int,b['cpu_stat'].splitlines()[0].split()[1:9]))
            delta=[y-x for x,y in zip(cpu_a,cpu_b)]
            ticks=[]
            for pid in set(a['process_io'])&set(b['process_io']):
                left,right=cpu_ticks(a['process_io'][pid]),cpu_ticks(b['process_io'][pid])
                if left is not None and right is not None and right>=left:ticks.append(right-left)
            cores=sum(ticks)/os.sysconf('SC_CLK_TCK')/dt if ticks else None
            powers=[int(g['hwmon'].get('power1_average')or g['hwmon'].get('power1_input'))/1e6
                    for sample in ss for g in sample['gpu'].values()
                    if g.get('hwmon',{}).get('power1_average')or g.get('hwmon',{}).get('power1_input')]

            rdma={};errors={}
            for dev,cs in b['rdma'].items():
                for key,value in cs.items():
                    change=value-a['rdma'].get(dev,{}).get(key,value)
                    if change and any(x in key for x in('err','retry','retrans','discard','drop','timeout')):errors[dev+'/'+key]=change
                    if key in('counters/port_xmit_data','counters/port_rcv_data'):rdma[key]=rdma.get(key,0)+change*4
            result.append(dict(request=path.name,mode=r.get('mode'),tokens=r['prompt_tokens'],host=host,sampled_seconds=dt,
                engine_prefill_seconds=r['engine_prefill_seconds'],engine_prefill_tps=r['engine_prefill_tps'],ttft_seconds=r['ttft_seconds'],
                mem_available_min_gib=min(s['memory']['MemAvailable']for s in ss)/2**30,
                gpu_busy_mean_percent=statistics.mean(busy)if busy else None,gpu_clock_mean_mhz=statistics.mean(clocks)if clocks else None,
                cpu_busy_percent=100*(sum(delta)-delta[3]-delta[4])/sum(delta),
                engine_cpu_cores=cores,engine_cpu_seconds_per_1000_tokens=1000*cores/r['engine_prefill_tps']if cores is not None else None,
                reported_power_mean_w=statistics.mean(powers)if powers else None,
                reported_energy_joules_per_token=statistics.mean(powers)/r['engine_prefill_tps']if powers else None,
                process_io_deltas={k:ib[k]-ia.get(k,ib[k])for k in ib},
                swapin_pages=vm_b.get('pswpin',0)-vm_a.get('pswpin',0),swapout_pages=vm_b.get('pswpout',0)-vm_a.get('pswpout',0),
                rdma_tx_mean_gbps=rdma.get('counters/port_xmit_data',0)*8/dt/1e9,
                rdma_rx_mean_gbps=rdma.get('counters/port_rcv_data',0)*8/dt/1e9,rdma_error_deltas=errors))
    return dict(run=run,records=result,limits='Interior sampled intervals omit request edges; counters are overlapping system observations, not additive critical-path phases. Cross-host wall-clock alignment is approximate. Physical process reads may include read amplification.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();r=analyze(a.run)
    path=W/'results'/(a.run+'-resources.json');path.write_text(json.dumps(r,indent=2))
    print(json.dumps(dict(output=str(path),records=len(r['records']),error_rows=sum(bool(v['rdma_error_deltas'])for v in r['records']))))
