#!/usr/bin/env python3
"""Reproducible fixed-original regression suite; default prints a plan without touching the engine."""
import argparse,datetime,json,subprocess,sys,time
from pathlib import Path
from performance_regression import cumulative
from production_compare import CANDIDATE,ORIGINAL
from research_window import W

SOURCE=Path(__file__).resolve().parents[2]
GROUPS=([32768],[65536],[4096,8192,16384])


def completed(sizes):
    runs=[]
    for p in sorted((W/'results').glob('production-compare-*-summary.json')):
        r=json.loads(p.read_text())
        if r['sizes']==sizes and r['original_reference']==ORIGINAL and r['latest_native']==CANDIDATE:
            runs.append(r['run'])
    return runs


def gap():
    ps=list((W/'receipts').glob('*-window.json'))
    if not ps:return
    p=max(ps,key=lambda p:p.stat().st_mtime);r=json.loads(p.read_text())
    if not r.get('finished')or not r.get('restored')or r.get('work_error')or r.get('recovery_errors'):
        raise RuntimeError('Inspect previous incomplete/failed recovery before another window: '+str(p))
    while time.monotonic()-r['recovery_finished']<62:time.sleep(2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true',help='Actually use the approved bounded engine windows; otherwise print the plan only')
    p.add_argument('--benchmark-source',type=Path,default=SOURCE,help='Clean committed checkout, preferably a pinned worktree while the main branch is being edited')
    a=p.parse_args()
    plan=dict(original_reference=ORIGINAL,candidate_native=CANDIDATE,groups=list(GROUPS),independent_window_checkpoints=[2,4,8],measured_repeats_per_process=3,pair_checkpoints=[6,12,24],profiles=['original','dma_off','dma_on'],orders=['ABC','CBA'],seeds=[20261205,20261206],cache_tiers_gib=0,filesystem_cache='unpurged',work_minutes=15,recovery_minutes=5,healthy_gap_seconds=62,minimum_available_gib=8,
      acceptance='All three throughput comparisons have positive stage-adjusted intervals; stop on a confirmed regression; retain remaining uncertainty at24pairs. Original reference and every raw observation stay unchanged.')
    print(json.dumps(plan),flush=True)
    if not a.run:return
    script=a.benchmark_source.resolve()/'tools/dsv41-hip/production_compare.py'
    if not script.is_file():raise RuntimeError('Benchmark controller is missing')
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    (W/'results'/('production-suite-plan-'+stamp+'.json')).write_text(json.dumps(plan,indent=2))
    for sizes in GROUPS:
        for target in (2,4,8):
            runs=completed(sizes)
            if len(runs)>target:continue
            while len(runs)<target:
                gap();i=len(runs)
                subprocess.run([sys.executable,str(script),'--sizes',','.join(map(str,sizes)),'--order','ABC'if i%2==0 else'CBA','--reps','3','--seed',str(20261205+i%2)],cwd=a.benchmark_source,check=True,timeout=1220)
                runs=completed(sizes)
            r=cumulative(runs)
            out=W/'results'/('production-suite-checkpoint-'+stamp+'-'+str(max(sizes))+'-'+str(target*3)+'.json');out.write_text(json.dumps(r,indent=2))
            states=[v['stage_adjusted_result']for c in r['cases']for v in c['comparisons'].values()]
            if 'regression'in states:raise RuntimeError('Confirmed regression; preserve data and investigate '+str(sizes))
            if all(v=='improvement'for v in states):break
        print(json.dumps(dict(group=sizes,report=r)),flush=True)
    print('ORIGINAL COMPARISON CONFIRMATION COMPLETE; actual captured service restored.',flush=True)

if __name__=='__main__':main()
