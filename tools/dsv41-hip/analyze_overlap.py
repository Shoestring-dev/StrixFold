#!/usr/bin/env python3
"""Analyze recovered AB/BA windows, excluding warmups and preserving per-request evidence."""
import argparse
import json
from pathlib import Path
import statistics
import sys
sys.path.insert(0,str(Path.home()/'tfp/prefill-optimization/worktree/tools/dsv41-hip'))
from research_window import W


def summary(values):
 return dict(n=len(values),median=statistics.median(values),min=min(values),max=max(values),stdev=statistics.stdev(values)if len(values)>1 else 0)

def analyze(runs):
 records=[];identities=[];expected={};groups={};commits=set();configs={}
 for run in runs:
  state=json.loads((W/'receipts'/(run+'-window.json')).read_text())
  if not state.get('finished')or not state.get('restored')or state.get('work_error'):raise ValueError('Incomplete/failed experiment')
  identity=json.loads((W/'results'/(run+'-identity.json')).read_text());identities.append(identity);commits.add(identity['bundle']['commit'])
  for block in identity['blocks']:
   rows=[json.loads(x)for x in Path(block['results']).read_text().splitlines()]
   for row in rows:
    size=row['prompt_tokens'];key=(row['preset'],size)
    if row['cached_tokens']!=0 or row['uncached_tokens']!=size:raise ValueError('Cached input')
    pair=(row['input_sha256'],row['token_ids_sha256'])
    if size in expected and pair!=expected[size]:raise ValueError('Changed input or generated tokens')
    expected[size]=pair
    cfg=(row['bulk_progress'],row.get('producer_poll_us',0),row['inflight'],row.get('schedule','round_robin'),row['signal_every'],row['chunk_mib'],row['window'])
    if key in configs and configs[key]!=cfg:raise ValueError('Changed settings between blocks')
    configs[key]=cfg
    if row['warmup']:continue
    records.append(row);groups.setdefault(key,[]).append(row)
 if len(commits)!=1:raise ValueError('Compare one build only')
 summaries=[]
 for(preset,size),rows in groups.items():
  s=dict(preset=preset,tokens=size,engine_tps=summary([r['engine_prefill_tps']for r in rows]),prefill_s=summary([r['engine_prefill_seconds']for r in rows]),ttft_s=summary([r['ttft_seconds']for r in rows]),decode_tps=summary([r['extras']['tensorfold']['tokens_per_second']for r in rows]),settings=configs[(preset,size)])
  baseline=groups.get((identities[0]['a'],size))
  if baseline:
   s['engine_gain_percent']=100*(s['engine_tps']['median']/statistics.median(r['engine_prefill_tps']for r in baseline)-1)
   s['ttft_reduction_percent']=100*(1-s['ttft_s']['median']/statistics.median(r['ttft_seconds']for r in baseline))
   s['decode_gain_percent']=100*(s['decode_tps']['median']/statistics.median(r['extras']['tensorfold']['tokens_per_second']for r in baseline)-1)
  summaries.append(s)
 complete_abba=(len(identities)==2 and[identity['order']for identity in identities]==['AB','BA']and identities[0]['a']==identities[1]['a']and identities[0]['b']==identities[1]['b'])
 candidates={s['preset']for s in summaries if s['preset']!=identities[0]['a']};gates={}
 for candidate in candidates:
  rows=[s for s in summaries if s['preset']==candidate]
  gates[candidate]=dict(complete_abba=complete_abba,both_contexts={s['tokens']for s in rows}=={32768,65536},
   speed=all(s.get('engine_gain_percent',-100)>=5 for s in rows),decode=all(s.get('decode_gain_percent',-100)>=-2 for s in rows),
   reached_2000_both=all(s['engine_tps']['median']>=2000 for s in rows),
   limits='Short performance gate only; full feature/mixed-load/memory checks and confirmation ABBA remain separate.')
 return dict(runs=runs,commit=next(iter(commits)),summaries=summaries,gates=gates,measured_requests=records,
  exact_generated_tokens_equal=True,limits='One warmup excluded per size/process. Engine-cold cached_tokens=0; OS filesystem caches are not purged. Per-request64-output-token decode is not aggregate8-stream throughput. Do not add overlapping GPU/communication/host intervals. No production promotion follows automatically.')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('runs',nargs='+');p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=analyze(a.runs)
 with a.output.open('x')as f:json.dump(r,f,indent=2);f.write('\n')
 print(json.dumps(dict(summaries=r['summaries'],gates=r['gates']),indent=2))
