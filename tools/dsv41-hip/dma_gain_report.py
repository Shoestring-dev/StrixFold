#!/usr/bin/env python3
"""Report paired immutable trials without treating within-process repeats as independent runs."""
import argparse
import json
import math
import statistics
from dma_request_resources import analyze
from research_window import W

T975={1:12.706205,2:4.302653,3:3.182446,4:2.776445,5:2.570582,6:2.446912,7:2.364624,
      8:2.306004,9:2.262157,10:2.228139,11:2.200985,12:2.178813,23:2.068658}


def interval(log_ratios):
    n=len(log_ratios)
    mean=statistics.mean(log_ratios)
    if n<2:return dict(clusters=n,change_percent=100*math.expm1(mean),ci95_percent=None)
    if n-1 not in T975:raise ValueError('No tabulated Student-t critical value for this cluster count')
    margin=T975[n-1]*statistics.stdev(log_ratios)/math.sqrt(n)
    return dict(clusters=n,change_percent=100*math.expm1(mean),
                ci95_percent=[100*math.expm1(mean-margin),100*math.expm1(mean+margin)])


def stats(values):
    return dict(n=len(values),median=statistics.median(values),min=min(values),max=max(values),
                stdev=statistics.stdev(values)if len(values)>1 else 0)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('runs',nargs='+')
    p.add_argument('--output',required=True)
    a=p.parse_args()
    raw={};resources={};summaries={}
    for run in a.runs:
        summary=json.loads((W/'results'/(run+'-summary.json')).read_text())
        receipt=json.loads((W/'receipts'/(run+'-window.json')).read_text())
        if not summary['full_logits_equal'] or not receipt.get('finished') or not receipt.get('restored') or receipt.get('work_error') or receipt.get('recovery_errors'):
            raise RuntimeError('Unqualified run/recovery receipt: '+run)
        summaries[run]=summary
        raw[run]=[json.loads(p.read_text())for p in(W/'results').glob(run+'-*.json')
            if p.name.rsplit('-',1)[-1].removesuffix('.json').isdecimal()]
        raw[run]=[r for r in raw[run]if not r.get('warmup',False)]
        resources[run]=analyze(run)['records']
    sizes=sorted({r['prompt_tokens']for rs in raw.values()for r in rs})
    cells=[]
    for size in sizes:
        for metric in ('engine_prefill_tps','ttft_seconds'):
            cluster=[];all_values={mode:[]for mode in('A','B')};pairs=0
            for run in a.runs:
                rs={mode:sorted((r for r in raw[run]if r['prompt_tokens']==size and r['mode']==mode),key=lambda r:r['repetition'])for mode in('A','B')}
                if not rs['A'] or len(rs['A'])!=len(rs['B']):raise RuntimeError('Incomplete paired inputs')
                for x,y in zip(rs['A'],rs['B']):
                    if x['input_sha256']!=y['input_sha256'] or x['token_ids_sha256']!=y['token_ids_sha256']:raise RuntimeError('Paired output mismatch')
                pairs+=len(rs['A'])
                cluster.append(statistics.mean(math.log(y[metric]/x[metric])for x,y in zip(rs['A'],rs['B'])))
                for mode in('A','B'):all_values[mode].extend(r[metric]for r in rs[mode])
            cells.append(dict(tokens=size,metric=metric,paired_requests=pairs,modes={mode:stats(v)for mode,v in all_values.items()},effect=interval(cluster)))
        for host in('andromeda','vivian'):
            cluster=[];all_values={mode:[]for mode in('A','B')}
            for run in a.runs:
                rs={mode:[r['engine_cpu_seconds_per_1000_tokens']for r in resources[run]if r['tokens']==size and r['host']==host and r['mode']==mode and r.get('engine_cpu_seconds_per_1000_tokens')is not None]for mode in('A','B')}
                if not rs['A'] or not rs['B']:continue
                cluster.append(math.log(statistics.median(rs['B'])/statistics.median(rs['A'])))
                for mode in('A','B'):all_values[mode].extend(rs[mode])
            if cluster:cells.append(dict(tokens=size,metric='engine_cpu_seconds_per_1000_tokens',host=host,
                modes={mode:stats(v)for mode,v in all_values.items()},effect=interval(cluster)))
    report=dict(runs=a.runs,orders=[summaries[r]['order']for r in a.runs],cells=cells,
        qualified_efficiency_profile=False,
        limits='Two-sided95% Student-t intervals on per-run log effects, clustering within-process repeats. Few run clusters give wide intervals. CPU estimates use interior1s samples, including their edge-extrapolation uncertainty. Guard trials are separate; no production or energy qualification follows from this report.')
    target=W/'results'/(a.output+'.json')
    with target.open('x')as out:json.dump(report,out,indent=2)
    print(json.dumps(dict(output=str(target),cells=len(cells))))


if __name__=='__main__':main()
