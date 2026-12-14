#!/usr/bin/env python3
"""Offline two-machine coherent-marker qualification; no model load, restore captured production."""
import datetime
import json
from pathlib import Path
import sys

SOURCE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(SOURCE/'tools/dsv41-hip'))
from dma_research import identity
from research_window import Window,W


def main():
    commit=identity();bundle='dma-host-signal-v1'
    if not(W/'deploy'/bundle/'NATIVE-SHA256.json').is_file():raise RuntimeError('Require immutable completed build')
    rid='dma-signal-gates-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    reports=[]
    with Window(rid)as window:
        window.sample(rid)
        base=[sys.executable,str(SOURCE/'tools/dsv41-hip/bulk_research.py'),'collective-pair','--bundle',bundle,
            '--modes','rdma_dmabuf','--bulk-progress','worker','--inflight','2','--schedule','oldest_first',
            '--chunk-mib','4','--window','4','--signal-every','1','--reps','20','--warmups','5']
        for fence,inplace in(('event',True),('host_signal',True),('host_signal',False)):
            label=f'{fence}-'+('inplace'if inplace else'separate')
            prefix=W/'results'/(rid+'-'+label)
            command=base+['--producer-fence',fence,'--prefix',str(prefix)]
            if inplace:command+=['--inplace']
            window.run(command,label,135,minimum=200)
            rows=[]
            for rank in(0,1):
                text=prefix.with_name(prefix.name+f'-rank{rank}.log').read_text()
                if 'ticket-gpu-validation:'not in text or 'cases=24 bad=0'not in text:raise RuntimeError('Missing GPU pattern gate')
                if fence=='host_signal'and'bulk_rdma_host_signal marker_queries='not in text:raise RuntimeError('No coherent-marker queries')
                rows.append(dict(rank=rank,gpu_pattern_cases=24,passed=True))
            reports.append(dict(label=label,checks=rows))
        for fault in('ticket_site','site','abort','close','stall','kill'):
            prefix=W/'results'/(rid+'-fault-'+fault)
            window.run(base+['--producer-fence','host_signal','--inplace','--fault',fault,'--prefix',str(prefix)],
                       'fault-'+fault,135,minimum=150)
            reports.append(dict(fault=fault,passed=True))
        report=dict(run=rid,bundle=bundle,controller_commit=commit,checks=reports,passed=True,
            limits='Standalone GPU-produced/verified original collective buffers, coherent markers and expected failures; not end-to-end performance acceptance.')
        (W/'results'/(rid+'-summary.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
