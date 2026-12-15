#!/usr/bin/env python3
"""Bounded ABC/CBA long-context comparisons, restoring service after each full prompt."""
import argparse,datetime,json,subprocess,sys,time
from pathlib import Path
from production_compare import ORIGINAL,CANDIDATE,PROFILES
from research_window import W

ROOT=Path(__file__).resolve().parent

def completed(tokens,block,seed):
    result={}
    for p in sorted((W/'results').glob('long-production-*-summary.json')):
        r=json.loads(p.read_text())
        if (r['tokens'],r['block'],r['seed'])!=(tokens,block,seed):continue
        assert r['original_reference']==ORIGINAL and r['latest_native']==CANDIDATE
        receipt=json.loads((W/'receipts'/(r['run']+'-window.json')).read_text())
        assert receipt.get('finished')and receipt.get('restored')and not receipt.get('work_error')and not receipt.get('recovery_errors')
        if r['mode']in result:raise RuntimeError('Duplicate observations require explicit review, not automatic selection')
        result[r['mode']]=r
    return result

def check(rows):
    if not rows:return
    assert len({r['input_sha256']for r in rows.values()})==1,'Input mismatch'
    assert len({r['token_ids_sha256']for r in rows.values()})==1,'Generated IDs differ'
    assert len({r['vocabulary']['sha256']for r in rows.values()})==1,'Full final FP32 vocabulary differs'

def gap():
    p=max((W/'receipts').glob('*-window.json'),key=lambda p:p.stat().st_mtime);r=json.loads(p.read_text())
    assert r.get('finished')and r.get('restored')and not r.get('work_error')and not r.get('recovery_errors'),str(p)
    while time.monotonic()-r['recovery_finished']<62:time.sleep(2)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sizes',default='120000,250000,500000')
    p.add_argument('--blocks',type=int,choices=(1,2),default=2);p.add_argument('--seed',type=int,default=20261205)
    p.add_argument('--approval',type=Path);p.add_argument('--run',action='store_true');a=p.parse_args()
    sizes=[int(v)for v in a.sizes.split(',')];assert sizes and len(set(sizes))==len(sizes)and all(n in(120000,250000,500000,1000000)for n in sizes)
    plan=dict(schema='strixfold-long-production-plan/1',original_reference=ORIGINAL,candidate_native=CANDIDATE,
        sizes=sizes,blocks=a.blocks,orders=['ABC','CBA'][:a.blocks],seed=a.seed,cache_tiers_gib=0,max_output_tokens=64,
        full_prompt_warmups=0,protocol='One full first-after-start uncached prompt per profile/process/window.42token readiness probe excluded. Retain both observations; two process samples do not establish a small performance gain.',
        work_and_recovery_minutes=[15,5],million_window='35work+5recovery only with explicit unexpired user approval',minimum_available_gib=8,healthy_gap_seconds=62)
    print(json.dumps(plan),flush=True)
    if not a.run:return
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    with(W/'results'/('long-production-plan-'+stamp+'.json')).open('x')as f:json.dump(plan,f,indent=2)
    for n in sizes:
        for block in range(1,a.blocks+1):
            rows=completed(n,block,a.seed);check(rows)
            for mode in(PROFILES if block==1 else tuple(reversed(PROFILES))):
                if mode in rows:continue
                gap();command=[sys.executable,str(ROOT/'long_production_trial.py'),'--tokens',str(n),'--mode',mode,'--block',str(block),'--seed',str(a.seed)]
                if n==1000000:
                    if not a.approval:raise RuntimeError('One-million-token extension requires user-approved window record; smaller results preserved and service restored')
                    command+=['--minutes','40','--approval',str(a.approval)]
                subprocess.run(command,cwd=ROOT.parents[1],check=True,timeout=2420 if n==1000000 else 1220)
                rows=completed(n,block,a.seed);check(rows)
            print(json.dumps(dict(tokens=n,block=block,exact_ids_and_full_vocabulary=True,results={m:dict(tps=r['engine_prefill_tps'],ttft=r['ttft_seconds'],run=r['run'])for m,r in rows.items()})),flush=True)
    print('LONG PRODUCTION SUITE COMPLETE; captured service restored.',flush=True)

if __name__=='__main__':main()
