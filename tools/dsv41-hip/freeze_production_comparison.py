#!/usr/bin/env python3
"""Freeze completed fixed-original comparisons into a new, independently replayable snapshot.

Read-only towards the engine. Never copy configuration text or environment dumps.
The output directory must not exist; older snapshots cannot be overwritten.
"""
import argparse
import csv
import datetime
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess

from dma_request_resources import analyze
from performance_regression import cumulative,verify_ledger
from research_window import W


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(runs,out):
    report=cumulative(runs);ledger=verify_ledger()
    out.mkdir(parents=True,exist_ok=False)
    originals={};fixtures={}
    def save(relative,value):
        path=out/relative;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value,indent=2)+'\n')
    def copy(path,relative):
        target=out/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target);originals[str(path.relative_to(W))]=digest(path)
    for run in runs:
        summary=json.loads((W/'results'/(run+'-summary.json')).read_text())
        copy(W/'results'/(run+'-summary.json'),Path('results')/(run+'-summary.json'))
        copy(W/'receipts'/(run+'-window.json'),Path('receipts')/(run+'-window.json'))
        for mode in ('original','dma_off','dma_on'):
            for n in summary['sizes']:
                for path in sorted((W/'results').glob(f'{run}-{mode}-{n}-[0-9].json')):
                    row=json.loads(path.read_text())
                    copy(path,Path('results')/path.name)
                    fixture=W/'benchmarks/realtext-v1/code'/str(row['seed'])/(str(n)+'.json')
                    assert digest(fixture)==row['fixture_sha256'],'Frozen input changed'
                    fixtures[str(fixture.relative_to(W))]=digest(fixture)
            for rank in (0,1):
                log=W/'profiles'/f'{run}-{mode}-rank{rank}.log'
                originals[str(log.relative_to(W))]=digest(log)
                if rank==0:
                    records=[json.loads(line)for line in log.read_text().splitlines()if line.startswith('{"prompt_logits"')]
                    save(Path('profiles')/(log.stem+'-vocabulary.json'),records)
        save(Path('results')/(run+'-resources.json'),analyze(run))
        for host in ('andromeda','vivian'):
            path=W/'profiles'/f'{run}-{host}.jsonl'
            originals[str(path.relative_to(W))]=digest(path)
            data=gzip.compress(path.read_bytes(),mtime=0)
            target=out/'profiles'/(path.name+'.gz');target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    for relative in fixtures:copy(W/relative,Path('inputs')/Path(relative).relative_to('benchmarks/realtext-v1'))
    for plan in sorted((W/'results').glob('original-comparison-confidence-plan*.json')):
        copy(plan,Path('plans')/plan.name)
    save('comparison.json',report)
    save('provenance.json',dict(schema='strixfold-original-comparison-snapshot/1',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        analysis_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),ledger=ledger,
        original_file_sha256=originals,fixture_sha256=fixtures,
        limits='Original raw request JSON includes retained warmups. Sampled counters overlap; not an additive critical path. Config contents and environment dumps excluded; hashes retained. Full rank logs remain at original paths with digests; vocabulary records are included. Compressed telemetry has no command lines or environments.'))
    table=io.StringIO();writer=csv.writer(table)
    writer.writerow(['tokens','mode','samples','median_uncached_tps','minimum_tps','maximum_tps','median_ttft_seconds'])
    for case in report['cases']:
        for mode,row in case['modes'].items():writer.writerow([case['tokens'],mode,row['samples'],row['median_tps'],row['min_tps'],row['max_tps'],row['median_ttft']])
    (out/'comparison.csv').write_text(table.getvalue())
    # Recompute from the copied evidence, so this snapshot works without ~/tfp.
    assert cumulative(runs,out)==report,'Snapshot cannot reproduce the analysis'
    files={str(p.relative_to(out)):digest(p)for p in sorted(out.rglob('*'))if p.is_file()}
    save('SHA256.json',files)
    return dict(output=str(out),files=len(files),runs=len(runs),replayed=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(freeze(a.runs,a.output)))

if __name__=='__main__':main()
