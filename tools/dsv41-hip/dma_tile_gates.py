#!/usr/bin/env python3
"""Offline two-machine producer-prefix qualification; no model load, restore captured production."""
import argparse
import datetime
import json
from pathlib import Path
import sys

SOURCE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(SOURCE/'tools/dsv41-hip'))
from dma_research import identity
from research_window import Window,W


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--bundle',default='dma-producer-tiles-v2');args=parser.parse_args()
    commit=identity();bundle=args.bundle
    if not(W/'deploy'/bundle/'NATIVE-SHA256.json').is_file():raise RuntimeError('Require immutable completed build')
    rid='dma-tile-gates-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    reports=[]
    with Window(rid)as window:
        window.sample(rid)
        base=[sys.executable,str(SOURCE/'tools/dsv41-hip/bulk_research.py'),'collective-pair','--bundle',bundle,
            '--modes','rdma_dmabuf','--bulk-progress','worker','--inflight','2','--schedule','oldest_first',
            '--chunk-mib','4','--window','4','--signal-every','1','--reps','20','--warmups','5']
        for tiles,fence,inplace in((1,'event',True),(2,'event',True),(4,'event',True),(4,'host_signal',True),(4,'event',False)):
            label=f'tiles{tiles}-{fence}-'+('inplace'if inplace else'separate')
            prefix=W/'results'/(rid+'-'+label)
            command=base+['--producer-tiles',str(tiles),'--producer-fence',fence,'--prefix',str(prefix)]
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
            window.run(base+['--producer-tiles','4','--producer-fence','host_signal','--inplace','--fault',fault,'--prefix',str(prefix)],
                       'fault-'+fault,135,minimum=150)
            reports.append(dict(fault=fault,passed=True))
        for fence in ('event','host_signal'):
            for fault in ('duplicate','out_of_order','abort','close','kill','withheld'):
                prefix=W/'results'/(rid+'-partial-'+fence+'-'+fault)
                window.run(base+['--producer-tiles','4','--producer-fence',fence,'--inplace','--tile-fault',fault,'--prefix',str(prefix)],
                           'partial-'+fence+'-'+fault,135,minimum=150)
                reports.append(dict(partial_failure=fault,producer_fence=fence,passed=True))
        report=dict(run=rid,bundle=bundle,controller_commit=commit,checks=reports,passed=True,partial_failures_passed=True,
            limits='Standalone GPU-produced/verified original collective buffers, actual partial producers, coherent markers and expected failures; not end-to-end performance acceptance.')
        (W/'results'/(rid+'-summary.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
