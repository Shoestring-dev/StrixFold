#!/usr/bin/env python3
"""Read and freeze exact-output long-context observations without pooling with the short-context protocol."""
import argparse,datetime,gzip,hashlib,json,math,statistics,subprocess
from pathlib import Path
from production_compare import ORIGINAL,CANDIDATE,ORIGINAL_CONFIG,PROFILES
from performance_regression import interval
from dma_request_resources import analyze
from research_window import W

def report(workspace=W):
    root=Path(workspace);groups={};all_rows=[];runs=[]
    for path in sorted((root/'results').glob('long-production-*-summary.json')):
        summary=json.loads(path.read_text());run=summary['run']
        assert summary['original_reference']==ORIGINAL and summary['latest_native']==CANDIDATE
        assert set(summary['artifacts'])=={'andromeda','vivian'}
        for proof in summary['artifacts'].values():
            assert proof['original_commit']==ORIGINAL and proof['original_config_sha256']==ORIGINAL_CONFIG and proof['candidate_commit']==CANDIDATE
        receipt=json.loads((root/'receipts'/(run+'-window.json')).read_text())
        assert receipt.get('finished')and receipt.get('restored')and not receipt.get('work_error')and not receipt.get('recovery_errors')
        row=json.loads((root/'results'/summary['request_file']).read_text());mode=summary['mode']
        assert row['mode']==mode and summary['vocabulary']['rows']==summary['tokens']
        assert row['cached_tokens']==0 and row['uncached_tokens']==row['prompt_tokens']==summary['tokens']
        assert row['source_commit']==(ORIGINAL if mode=='original'else CANDIDATE)==summary['source_commit']
        ids=row['extras']['tensorfold']['token_ids'];assert ids and hashlib.sha256(json.dumps(ids).encode()).hexdigest()==summary['token_ids_sha256']==row['token_ids_sha256']
        assert row['input_sha256']==summary['input_sha256']
        key=(summary['tokens'],summary['block'],summary['seed']);group=groups.setdefault(key,{})
        assert mode not in group,'Duplicate sample must be explicitly reviewed'
        group[mode]=dict(summary=summary,row=row);all_rows.append(row);runs.append(run)
    complete=[];pending=[]
    for key,g in groups.items():
        assert len({r['row']['input_sha256']for r in g.values()})==1
        assert len({r['row']['token_ids_sha256']for r in g.values()})==1,'Generated outputs differ'
        assert len({r['summary']['vocabulary']['sha256']for r in g.values()})==1,'Full final vocabulary differs'
        if set(g)!=set(PROFILES):pending.append(dict(tokens=key[0],block=key[1],available=list(g)));continue
        complete.append((key,g))
    cases=[]
    for n in sorted({key[0]for key,g in complete}):
        blocks=[g for key,g in complete if key[0]==n];modes={}
        for mode in PROFILES:
            rows=[g[mode]['row']for g in blocks];rates=[r['engine_prefill_tps']for r in rows];times=[r['ttft_seconds']for r in rows]
            modes[mode]=dict(samples=len(rows),median_tps=statistics.median(rates),min_tps=min(rates),max_tps=max(rates),median_ttft=statistics.median(times),min_ttft=min(times),max_ttft=max(times))
        effects={}
        for a,b in(('original','dma_off'),('original','dma_on'),('dma_off','dma_on')):
            effects[a+'_to_'+b]=dict(throughput=interval([math.log(g[b]['row']['engine_prefill_tps']/g[a]['row']['engine_prefill_tps'])for g in blocks]),pairs=len(blocks))
            effects[a+'_to_'+b]['throughput'].pop('stage_adjusted_ci_percent',None)
        fingerprints=sorted({(g['original']['row']['input_sha256'],g['original']['row']['fixture_sha256'],g['original']['row']['seed'])for g in blocks})
        cases.append(dict(tokens=n,modes=modes,comparisons=effects,workload_fingerprints=[list(v)for v in fingerprints],exact_generated_ids=True,full_final_vocabulary_equal=True))
    return dict(schema='strixfold-long-production-comparison/1',original_reference=ORIGINAL,candidate_native=CANDIDATE,
        runs=runs,cases=cases,pending_blocks=pending,measurement_protocol='first-full-request-per-restart/v1',
        limits='First full prompt after each model restart; no full-size warmup,42token readiness probe excluded. Prompt caches0; filesystem unpurged. Two planned ABC/CBA logical blocks, each mode in its own recovered window. Medians with two observations are averages of two values. Any confidence intervals are exploratory; do not advertise a small confirmed gain from two observations or pool with the short-context warmup protocol.')

def freeze(out):
    result=report();assert not result['pending_blocks'],'Finish or explicitly report incomplete blocks before freezing'
    out.mkdir(parents=True,exist_ok=False);originals={};fixtures={}
    def copy(p,relative):
        q=out/relative;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(p.read_bytes());originals[str(p.relative_to(W))]=hashlib.sha256(p.read_bytes()).hexdigest()
    for run in result['runs']:
        summary=json.loads((W/'results'/(run+'-summary.json')).read_text())
        for name in(run+'-summary.json',summary['request_file']):copy(W/'results'/name,Path('results')/name)
        copy(W/'receipts'/(run+'-window.json'),Path('receipts')/(run+'-window.json'))
        receipt=json.loads((W/'receipts'/(run+'-window.json')).read_text())
        if receipt.get('extended_authorization'):
            auth=receipt['extended_authorization'];p=Path(auth['path'])
            assert hashlib.sha256(p.read_bytes()).hexdigest()==auth['sha256']
            if not(out/'authorizations'/p.name).exists():copy(p,Path('authorizations')/p.name)
        row=json.loads((W/'results'/summary['request_file']).read_text());fixtures[row['fixture_relative']]=row['fixture_sha256']
        resources=analyze(run);(out/'results'/(run+'-resources.json')).write_text(json.dumps(resources,indent=2)+'\n')
        for host in('andromeda','vivian'):
            p=W/'profiles'/(run+'-'+host+'.jsonl');q=out/'profiles'/(p.name+'.gz');q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(gzip.compress(p.read_bytes(),mtime=0));originals[str(p.relative_to(W))]=hashlib.sha256(p.read_bytes()).hexdigest()
        for rank in(0,1):
            p=W/'profiles'/(run+f'-rank{rank}.log');originals[str(p.relative_to(W))]=hashlib.sha256(p.read_bytes()).hexdigest()
    for relative,h in fixtures.items():
        p=W/relative;assert hashlib.sha256(p.read_bytes()).hexdigest()==h;copy(p,Path('inputs')/Path(relative).relative_to('benchmarks/realtext-long-v1'))
        meta=p.parent/'corpus.json';target=Path('inputs')/Path(relative).relative_to('benchmarks/realtext-long-v1').parent/'corpus.json'
        if not(out/target).exists():copy(meta,target)
    for p in sorted((W/'results').glob('long-production-plan-*.json')):copy(p,Path('plans')/p.name)
    (out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    assert report(out)==result,'Copied evidence cannot reproduce the analysis'
    (out/'provenance.json').write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),analysis_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),original_file_sha256=originals),indent=2)+'\n')
    hashes={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()for p in sorted(out.rglob('*'))if p.is_file()}
    (out/'SHA256.json').write_text(json.dumps(hashes,indent=2)+'\n');return dict(output=str(out),files=len(hashes),replayed=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--evidence-root',type=Path,default=W);p.add_argument('--freeze',type=Path);a=p.parse_args()
    print(json.dumps(freeze(a.freeze)if a.freeze else report(a.evidence_root),indent=2))
