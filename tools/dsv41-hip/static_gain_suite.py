#!/usr/bin/env python3
"""Bounded fixed-profile confirmation at predeclared 12/24 paired-observation stages.

One independent ABBA window is one confidence cluster. Repeated observations in
that window improve its estimate without inflating the cluster count.
"""
import argparse
import datetime
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

from research_window import W
from dma_research import identity

# Two-sided 95% Student-t critical values, df 1..9.
T95 = (None, 12.706205, 4.302653, 3.182446, 2.776445,
       2.570582, 2.446912, 2.364624, 2.306004, 2.262157)
BASE = '6f2c542741dcece533ce66b08d412b7ed240436d'
CANDIDATE = '7c845b73210d63aa71094fb6385dc3afce703ac8'


def clean_recovery(run):
    receipt = json.loads((W/'receipts'/(run+'-window.json')).read_text())
    if not receipt.get('finished') or receipt.get('work_error') or not receipt.get('restored') or receipt.get('recovery_errors'):
        raise RuntimeError('Unclean recovery: '+run)
    return receipt


def healthy_gap(receipt):
    while time.monotonic() - receipt['recovery_finished'] < 62:
        time.sleep(2)


def report(runs):
    effects = []
    all_rows = []
    fixture_hashes = {}
    output_hashes = {}
    tokens = None
    for run in runs:
        clean_recovery(run)
        summary = json.loads((W/'results'/(run+'-summary.json')).read_text())
        if not summary['exact_tokens'] or not summary['full_logits_equal'] or summary['tiles'] != 2:
            raise RuntimeError('Qualification or profile mismatch')
        if tokens is not None and tokens != summary['tokens']:
            raise RuntimeError('Mixed context sizes')
        tokens = summary['tokens']
        rows = []
        for block, mode in enumerate(('A','B','B','A')):
            paths = sorted((W/'results').glob(f'{run}-block{block}-{mode}-[0-9].json'))
            if len(paths) not in (2, 4):
                raise RuntimeError('Incomplete process records: '+run)
            for path in paths:
                r = json.loads(path.read_text())
                expected = BASE if mode == 'A' else CANDIDATE
                if r['cached_tokens'] != 0 or r['native_commit'] != expected or r['mode'] != mode:
                    raise RuntimeError('Cache/native/mode mismatch')
                seed = r['seed']
                for mapping, key in ((fixture_hashes, 'fixture_sha256'), (output_hashes, 'token_ids_sha256')):
                    value = r[key]
                    if seed in mapping and mapping[seed] != value:
                        raise RuntimeError('Changed fixture or generated tokens')
                    mapping[seed] = value
                if not r['warmup']:
                    rows.append(r)
        pairs = []
        for seed in (20261205, 20261206):
            by = {m: sorted((r for r in rows if r['mode']==m and r['seed']==seed), key=lambda r:r['repetition']) for m in ('A','B')}
            if not by['A'] or len(by['A']) != len(by['B']):
                raise RuntimeError('Unmatched observations')
            pairs.extend(math.log(b['engine_prefill_tps']/a['engine_prefill_tps']) for a,b in zip(by['A'],by['B']))
        effects.append(statistics.mean(pairs))
        all_rows.extend(rows)
    if len(effects) < 2 or len(effects) > 10:
        raise RuntimeError('Unsupported number of independent confidence clusters')
    mean = statistics.mean(effects)
    margin = T95[len(effects)-1] * statistics.stdev(effects)/math.sqrt(len(effects))
    ci = [100*math.expm1(mean-margin), 100*math.expm1(mean+margin)]
    modes = {}
    for mode in ('A','B'):
        rows = [r for r in all_rows if r['mode']==mode]
        modes[mode] = dict(samples=len(rows), median_tps=statistics.median(r['engine_prefill_tps'] for r in rows),
                           median_ttft=statistics.median(r['ttft_seconds'] for r in rows),
                           min_tps=min(r['engine_prefill_tps'] for r in rows), max_tps=max(r['engine_prefill_tps'] for r in rows))
    # Two predeclared stage checks/context: use97.5% intervals for retention
    # (Bonferroni gives at least95% coverage across the12/24 checks).
    staged_t = {4:4.176534846, 10:2.685010846}.get(len(effects))
    stage_ci = None
    if staged_t is not None:
        stage_margin = staged_t * statistics.stdev(effects)/math.sqrt(len(effects))
        stage_ci = [100*math.expm1(mean-stage_margin),100*math.expm1(mean+stage_margin)]
    return dict(tokens=tokens, runs=runs, clusters=len(effects), paired_observations=len(all_rows)//2,
                mean_window_gain_percent=100*math.expm1(mean), ci95_window_percent=ci,
                window_effects_percent=[100*math.expm1(x) for x in effects], summary=modes,
                stage_adjusted_ci_percent=stage_ci, speed_gain_qualified=stage_ci is not None and stage_ci[0]>0, exact_tokens=True, full_logits_equal=True,
                caveats='Each window has four restarted processes in ABBA order, one retained warmup/process. CI uses equally weighted independent window means; within-window repeats are not independent clusters. Same two frozen code fixtures; engine caches0, filesystem unpurged. Checkpoints at12 then24 pairs. Retention uses97.5% pointwise stage intervals at the two predeclared12/24 checks/context (Bonferroni95% simultaneous stage coverage). No cross-workload or 2K claim.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--initial32',required=True);p.add_argument('--initial65',required=True)
    p.add_argument('--after-steal',action='store_true',help='Wait for the already queued long helper screen and its clean recovery')
    a=p.parse_args();commit=identity()
    plan=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), controller_commit=commit,
              stages=[12,24], initial={32768:a.initial32,65536:a.initial65}, extra_windows_per_context=[3,6],
              reps_per_new_process=1, recovery_gap_seconds=62,
              stop='After a complete checkpoint batch if lower stage-adjusted95%-coverage CI>0; otherwise continue to24 and report inconclusive. Any failure stops the suite.')
    (W/'results/dma-static-confirmation-plan.json').write_text(json.dumps(plan,indent=2))
    if a.after_steal:
        deadline=time.monotonic()+7200
        while time.monotonic()<deadline:
            paths=list((W/'receipts').glob('dma-steal-long-*-window.json'))
            if paths:
                path=max(paths,key=lambda x:x.stat().st_mtime);r=json.loads(path.read_text())
                if r.get('finished'):
                    clean_recovery(path.name.removesuffix('-window.json'));healthy_gap(r);break
            time.sleep(2)
        else:
            raise RuntimeError('Bounded helper wait expired')
    results={32768:[a.initial32],65536:[a.initial65]}
    for target, count in ((12,3),(24,6)):
        for tokens,runs in results.items():
            if target==24 and report(runs)['speed_gain_qualified']:
                continue
            for _ in range(count):
                paths=list((W/'receipts').glob('*-window.json'))
                latest=max(paths,key=lambda x:x.stat().st_mtime)
                healthy_gap(clean_recovery(latest.name.removesuffix('-window.json')))
                before=set((W/'results').glob(f'dma-static-final-*-{tokens}-tiles2-summary.json'))
                subprocess.run([sys.executable,str(Path(__file__).with_name('static_gain_trial.py')),
                                '--tiles','2','--tokens',str(tokens),'--reps','1'],check=True,timeout=1220)
                new=set((W/'results').glob(f'dma-static-final-*-{tokens}-tiles2-summary.json'))-before
                if len(new)!=1:
                    raise RuntimeError('Missing or ambiguous new confirmation report')
                runs.append(json.loads(new.pop().read_text())['run'])
                result=report(runs)
                (W/'results'/f'dma-static-confirmation-{tokens}.json').write_text(json.dumps(result,indent=2))
            result=report(runs)
            if result['paired_observations']!=target:
                raise RuntimeError('Unexpected checkpoint sample count')
            print(json.dumps(dict(checkpoint=target,**result)),flush=True)
    print('Fixed-profile confirmation finished; captured production restored.',flush=True)

if __name__=='__main__':main()
