#!/usr/bin/env python3
"""Read-only fixed-original cumulative report and branch regression accounting."""
import argparse
import hashlib
import functools
import json
import math
from pathlib import Path
import statistics
import subprocess
from production_compare import CANDIDATE, ORIGINAL, ORIGINAL_CONFIG, PROFILES
from research_window import W

ROOT=Path(__file__).resolve().parent
T95={1:12.706205,2:4.302653,3:3.182446,4:2.776445,5:2.570582,6:2.446912,7:2.364624,9:2.262157,11:2.200985,23:2.068658}


def student_cdf(x,df):
    # Integrate the Student-t density with t=sqrt(df)*tan(theta).
    # Integer-degree cosine integrals use a closed recurrence, no external package.
    theta=math.atan(x/math.sqrt(df));power=df-1
    integral=theta if power%2==0 else math.sin(theta)
    first=2 if power%2==0 else 3
    for n in range(first,power+1,2):
        integral=math.sin(theta)*math.cos(theta)**(n-1)/n+(n-1)*integral/n
    factor=math.exp(math.lgamma((df+1)/2)-.5*math.log(math.pi)-math.lgamma(df/2))
    return .5+factor*integral


@functools.lru_cache(maxsize=32)
def critical(df,confidence):
    target=(1+confidence)/2;lo=0.;hi=1.
    while student_cdf(hi,df)<target:hi*=2
    for _ in range(80):
        mid=(lo+hi)/2
        if student_cdf(mid,df)<target:lo=mid
        else:hi=mid
    return (lo+hi)/2


def interval(effects):
    mean=statistics.mean(effects);count=len(effects)
    result=dict(percent=100*math.expm1(mean),clusters=count,ci95_percent=None,stage_adjusted_ci_percent=None)
    if count<2:return result
    sem=statistics.stdev(effects)/math.sqrt(count)
    for key,confidence in (('ci95_percent',.95),('stage_adjusted_ci_percent',1-.05/3)):
        if key.startswith('stage')and count not in(2,4,8):continue
        d=critical(count-1,confidence)*sem
        result[key]=[100*math.expm1(mean-d),100*math.expm1(mean+d)]
    return result


def direction(effect,interval_key='ci95_percent'):
    ci=effect[interval_key]
    if ci is None:return 'insufficient independent runs'
    if ci[0]>0:return 'improvement'
    if ci[1]<0:return 'regression'
    return 'inconclusive'


def verify_ledger():
    frozen=json.loads((ROOT/'performance/original-production.json').read_text())
    assert frozen['commit']==ORIGINAL and frozen['original_config_sha256']==ORIGINAL_CONFIG
    assert len(frozen['native_files'])==225
    rows=json.loads((ROOT/'performance/improvements.json').read_text())['improvements']
    for row in rows:
        for commit in [row['commit'],*row.get('supporting_commits',[])]:
            subprocess.run(['git','merge-base','--is-ancestor',commit,'HEAD'],cwd=ROOT,check=True)
        for name,digest in row.get('evidence_sha256',{}).items():
            if hashlib.sha256((ROOT.parents[1]/name).read_bytes()).hexdigest()!=digest:
                raise RuntimeError('Historical evidence changed: '+name)
        if row['status'].startswith('retained') and not row.get('evidence'):
            raise RuntimeError('A retained improvement must carry measurement/qualification evidence')
    subprocess.run(['git','diff','--quiet',CANDIDATE,'HEAD','--','zig'],cwd=ROOT,check=True)
    return dict(original_reference=ORIGINAL,validated_native=CANDIDATE,improvements=len(rows),all_changes_on_branch=True,native_source_matches_tested_artifact=True)


def cumulative(runs,workspace=W):
    workspace=Path(workspace)
    windows={};all_rows=[];native_candidate=None
    for run in runs:
        summary=json.loads((workspace/'results'/(run+'-summary.json')).read_text())
        receipt=json.loads((workspace/'receipts'/(run+'-window.json')).read_text())
        assert receipt.get('finished')and receipt.get('restored')and not receipt.get('work_error')and not receipt.get('recovery_errors')
        assert summary['original_reference']==ORIGINAL
        if native_candidate is None:native_candidate=summary['latest_native']
        assert summary['latest_native']==native_candidate,'Do not pool different candidate builds'
        assert summary['exact_generated_ids']and summary['full_final_vocabulary_equal']
        for host,proof in summary['artifacts'].items():
            assert proof['original_commit']==ORIGINAL and proof['original_config_sha256']==ORIGINAL_CONFIG
            assert proof['candidate_commit']==native_candidate
        rows=[]
        for mode in PROFILES:
            for n in summary['sizes']:
                paths=sorted((workspace/'results').glob(f'{run}-{mode}-{n}-[0-9].json'))
                assert len(paths)==summary['reps']+1
                for path in paths:
                    r=json.loads(path.read_text());assert r['mode']==mode
                    assert r['cached_tokens']==0 and r['uncached_tokens']==r['prompt_tokens']
                    expected=ORIGINAL if mode=='original'else native_candidate
                    assert r['source_commit']==expected
                    ids=r['extras']['tensorfold']['token_ids']
                    assert ids and hashlib.sha256(json.dumps(ids).encode()).hexdigest()==r['token_ids_sha256']
                    if not r['warmup']:rows.append(r)
        windows[run]=rows;all_rows.extend(rows)
    cases=[]
    for n in sorted({r['prompt_tokens']for r in all_rows}):
        modes={}
        for mode in PROFILES:
            rs=[r for r in all_rows if r['prompt_tokens']==n and r['mode']==mode]
            modes[mode]=dict(samples=len(rs),median_tps=statistics.median(r['engine_prefill_tps']for r in rs),median_ttft=statistics.median(r['ttft_seconds']for r in rs),min_tps=min(r['engine_prefill_tps']for r in rs),max_tps=max(r['engine_prefill_tps']for r in rs))
        effects={}
        for control,candidate in (('original','dma_off'),('original','dma_on'),('dma_off','dma_on')):
            speed=[];ttft=[];count=0
            for run,rows in windows.items():
                by={m:sorted((r for r in rows if r['prompt_tokens']==n and r['mode']==m),key=lambda r:r['repetition'])for m in (control,candidate)}
                if not by[control]:continue
                assert len(by[control])==len(by[candidate])
                rates=[];times=[]
                for a,b in zip(by[control],by[candidate]):
                    assert a['input_sha256']==b['input_sha256']and a['token_ids_sha256']==b['token_ids_sha256']
                    rates.append(math.log(b['engine_prefill_tps']/a['engine_prefill_tps']))
                    times.append(math.log(b['ttft_seconds']/a['ttft_seconds']));count+=1
                speed.append(statistics.mean(rates));ttft.append(statistics.mean(times))
            throughput=interval(speed);latency=interval(ttft)
            effects[control+'_to_'+candidate]=dict(pairs=count,throughput=throughput,throughput_result=direction(throughput),stage_adjusted_result=direction(throughput,'stage_adjusted_ci_percent'),ttft_change=latency,
               interpretation='Positive throughput is faster; positive TTFT change is slower. CI clusters by independent restarted three-profile window.')
        fingerprints=sorted({(r['input_sha256'],r.get('fixture_sha256'),r.get('seed'))for r in all_rows if r['prompt_tokens']==n},key=repr)
        cases.append(dict(tokens=n,modes=modes,comparisons=effects,workload_fingerprints=[list(v)for v in fingerprints]))
    return dict(schema='strixfold-cumulative-production-comparison/1',original_reference=ORIGINAL,candidate_native=native_candidate,runs=runs,cases=cases,confidence_policy='Window clusters;95% pointwise intervals plus98.3333% intervals at2/4/8windows (default6/12/24paired observations), controlling three stage checks at95% per comparison. Fixed original reference.',
                limits='Fixed original-production reference; never an intermediate DMA baseline. All values are direct same-input comparisons, with no added historical percentages. Cache tiers disabled, filesystem unpurged, pretokenized completions,64output reservation,one request active,all model features/capacity preserved. Few independent windows can produce wide intervals; within-process repeats are not independent clusters.')



def compare_snapshots(previous,current):
    if previous['original_reference']!=ORIGINAL or current['original_reference']!=ORIGINAL:
        raise ValueError('The original-production reference must remain fixed')
    if previous.get('measurement_protocol')!=current.get('measurement_protocol'):
        raise ValueError('Measurement protocols differ; keep restart-cold and warmup-based results separate')
    old={r['tokens']:r for r in previous['cases']};new={r['tokens']:r for r in current['cases']}
    if old.keys()!=new.keys():raise ValueError('Context grids differ; do not compare unmatched snapshots')
    rows=[]
    for n,a in old.items():
        b=new[n]
        if not a.get('workload_fingerprints')or a['workload_fingerprints']!=b.get('workload_fingerprints'):
            raise ValueError('Frozen inputs differ; do not subtract unrelated benchmark results')
        for mode in ('dma_off','dma_on'):
            before=a['modes'][mode];after=b['modes'][mode]
            rate=100*(after['median_tps']/before['median_tps']-1)
            ttft=100*(after['median_ttft']/before['median_ttft']-1)
            key='original_to_'+mode
            relative=100*math.expm1(math.log1p(b['comparisons'][key]['throughput']['percent']/100)-math.log1p(a['comparisons'][key]['throughput']['percent']/100))
            rows.append(dict(tokens=n,mode=mode,throughput_change_percent=rate,ttft_change_percent=ttft,original_normalized_change_percent=relative,potential_regression=rate<0 or ttft>0 or relative<0))
    return dict(schema='strixfold-branch-snapshot-difference/1',original_reference=ORIGINAL,
                previous_native=previous['candidate_native'],current_native=current['candidate_native'],cases=rows,
                qualification='Diagnostic cross-snapshot differences, not a causal regression proof. Potential regressions require a paired previous-artifact versus new-artifact run with identical frozen inputs/settings; use dma_gain_trial.py and preserve both cumulative snapshots. Filesystem and system state can vary.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('verify','report','compare'));p.add_argument('--runs',nargs='+');p.add_argument('--output',type=Path)
    p.add_argument('--previous',type=Path);p.add_argument('--current',type=Path)
    p.add_argument('--evidence-root',type=Path,default=W,help='Workspace or committed snapshot containing results/ and receipts/')
    a=p.parse_args()
    if a.command=='verify':print(json.dumps(verify_ledger()));return
    if a.command=='compare':
        if not a.previous or not a.current:p.error('compare requires --previous and --current')
        print(json.dumps(compare_snapshots(json.loads(a.previous.read_text()),json.loads(a.current.read_text())),indent=2));return
    if not a.runs or not a.output:p.error('report requires --runs and --output')
    result=cumulative(a.runs,a.evidence_root)
    with a.output.open('x')as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))

if __name__=='__main__':main()
