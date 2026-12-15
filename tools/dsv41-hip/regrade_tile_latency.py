#!/usr/bin/env python3
"""Grade completed short/solo data after a reserved-budget stop; never modify the failed receipt."""
import argparse,hashlib,json,math,statistics,subprocess
from pathlib import Path
from research_window import W


def p95(v):return sorted(v)[math.ceil(.95*len(v))-1]

def main():
 p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();run=a.run
 if not run.startswith('dma-tile-latency-')or'/'in run:raise ValueError('Literal tile-latency run required')
 receipt=W/'receipts'/(run+'-window.json');state=json.loads(receipt.read_text())
 if not state.get('finished')or not state.get('restored')or state.get('recovery_errors'):raise RuntimeError('Require verified complete recovery')
 if 'Work budget exhausted; recovery takes precedence'not in(state.get('work_error')or''):raise RuntimeError('Only a known work-reserve stop can be regraded')
 raw=W/'results'/(run+'-client.records.json');rows=json.loads(raw.read_text());cases=len([r for r in rows if r['stage']=='shared_short'and not r['warmup']and r['prompt_tokens']==512 and r['mode']=='A'])
 if cases not in(6,12,24)or len(rows)!=6*cases+12:raise RuntimeError('Incomplete core experiment')
 for rank in(0,1):
  dest=W/'profiles'/(run+f'-rank{rank}.log')
  if not dest.exists():
   if rank==0:subprocess.run(['scp','-q',f'node0:tfp/prefill-optimization/runs/{run}/rank0.log',str(dest)],check=True,timeout=15)
   else:dest.write_bytes((W/'runs'/run/'rank1.log').read_bytes())
 entries=[json.loads(l)for l in(W/'profiles'/(run+'-rank0.log')).read_text().splitlines()if l.startswith('{"prompt_logits"')and json.loads(l)['rows']in{512,4096}]
 if not entries or entries[0]['rows']!=512:raise RuntimeError('Missing declared background start')
 entries=entries[1:1+len(rows)]
 if len(entries)!=len(rows):raise RuntimeError('Incomplete full-vocabulary logits')
 exact={}
 for e,r in zip(entries,rows):
  if e['rows']!=r['prompt_tokens']or r['cached_tokens']!=0:raise RuntimeError('Incomplete exact accounting')
  key=(r['stage'],r['prompt_tokens'],r['case']);value=(e['sha256'],r['token_ids_sha256'])
  if key in exact and exact[key]!=value:raise RuntimeError('Core full FP32 logits or generated tokens changed')
  exact[key]=value
 short=[]
 for n in(512,4096):
  cells={m:[r for r in rows if r['stage']=='shared_short'and not r['warmup']and r['prompt_tokens']==n and r['mode']==m]for m in('A','B')}
  if any(len(rs)!=cases for rs in cells.values()):raise RuntimeError('Incomplete short pairs')
  values={m:dict(median=statistics.median(r['ttft_seconds']for r in rs),p95=p95([r['ttft_seconds']for r in rs]),max_background_gap=max(r['background_max_gap_seconds']for r in rs))for m,rs in cells.items()}
  short.append(dict(tokens=n,modes=values,p95_ratio=values['B']['p95']/values['A']['p95'],max_gap_ratio=values['B']['max_background_gap']/values['A']['max_background_gap']))
 solo={m:[r['solo_decode_tps']for r in rows if r['stage']=='solo_decode'and r['mode']==m]for m in('A','B')}
 if any(len(x)!=6 for x in solo.values()):raise RuntimeError('Incomplete solo decode pairs')
 ratio=statistics.median(solo['B'])/statistics.median(solo['A']);needed=[];extended={};mixed={}
 for value in(1,2):
  f=W/'results'/(run+f'-mixed-{value}.json')
  if f.exists():mixed[value]=json.loads(f.read_text())
 if len(mixed)==2:
  extended['long_mixed_max_gap_ratio']=mixed[2]['mixed_decode']['max_event_gap_s']/mixed[1]['mixed_decode']['max_event_gap_s']
  if not all(r['passed']for r in mixed.values()):raise RuntimeError('Completed mixed exactness failed')
 else:needed.append('mixed')
 for name,script in(('c8','multi_prefill_check'),('vision','vision_check')):
  f=W/'results'/(run+'-'+script+'.json')
  if f.exists():
   r=json.loads(f.read_text())
   if not r['passed']:raise RuntimeError('Completed feature check failed')
   extended[name]=True
  else:needed.append(name)
 passed=all(x['p95_ratio']<=1.02 and x['max_gap_ratio']<=1.05 for x in short)and ratio>=.98
 report=dict(run=run,source_receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),original_failure=state['work_error'],cases=cases,short=short,solo_decode_ratio=ratio,full_logits_equal=True,exact_generated_tokens=True,core_passed=passed,completed_extended=extended,needed_checks=needed,limits='Offline qualification of already completed core data. Original failed reserved-budget receipt and every sample remain unchanged. Missing functional checks require a new bounded window; this is not a complete retention claim.')
 out=W/'results'/(run+'-core-qual.json')
 with out.open('x')as f:json.dump(report,f,indent=2)
 print(json.dumps(report),flush=True)
if __name__=='__main__':main()
