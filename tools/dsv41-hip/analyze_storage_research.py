#!/usr/bin/env python3
"""Matched lookup evidence; buffered and OS-cache-bypass regimes stay separate."""
import collections
import json
from pathlib import Path
import statistics
from research_window import W

rows=[]
for p in sorted((W/'results').glob('storage-*.jsonl')):
 for line in p.read_text().splitlines():
  r=json.loads(line)
  if'case_key'in r:rows.append(dict(r,run=p.stem))
if not rows:raise SystemExit('No completed storage cases')
by=collections.defaultdict(list);outputs=collections.defaultdict(set);pairs=collections.defaultdict(list)
for r in rows:
 by[(r['regime'],r['host'],r['io_mode'],r['workers'])].append(r)
 outputs[r['ids_sha256']].add(r['output_fnv64'])
 pairs[(r['regime'],r['case_key'])].append(r)
assert all(len(v)==1 for v in outputs.values()),'Different data bytes between modes/hosts'
assert all(len(v)==2 and{r['host']for r in v}=={'andromeda','vivian'}for v in pairs.values()),'Incomplete host pair'
summary=[]
for k,rs in sorted(by.items()):
 summary.append({'regime':k[0],'host':k[1],'io_mode':k[2],'workers_plus_caller':k[3]+1,'n':len(rs),
  'median_read_ms':statistics.median(r['read_ms']for r in rs),'min_read_ms':min(r['read_ms']for r in rs),'max_read_ms':max(r['read_ms']for r in rs),
  'median_p99_us_upper':statistics.median(r['latency_p99_ns_upper']/1000 for r in rs),
  'median_physical_read_mb':statistics.median(r['physical_read_bytes']/1e6 for r in rs),
  'min_available_gib':min(min(r[x]['memory']['MemAvailable']for x in('before','after'))for r in rs)/2**30})
ratios=collections.defaultdict(list)
for (regime,key),rs in pairs.items():
 a=next(r for r in rs if r['host']=='andromeda');b=next(r for r in rs if r['host']=='vivian')
 ratios[(regime,a['io_mode'],a['workers'])].append(a['read_ms']/b['read_ms'])
matched=[{'regime':k[0],'io_mode':k[1],'workers':k[2],'n':len(v),'andromeda_over_vivian_read_time_median':statistics.median(v)}for k,v in sorted(ratios.items())]
page_bound=[]
for sha in sorted(outputs):
 r=next(r for r in rows if r['ids_sha256']==sha and r['io_mode']=='direct')
 saved=max(0,1-r['unique_pages']*4096/r['pread_returned_bytes'])
 page_bound.append({'ids_sha256':sha,'layer':r['layer'],'rank_assignment':r['rank_assignment'],'unique_pages':r['unique_pages'],
  'aligned_pages_returned':r['pread_returned_bytes']/4096,'redundant_page_byte_fraction':saved})
maxsaving=max(r['redundant_page_byte_fraction']for r in page_bound)
result={'trials':len(rows),'matched_pairs':len(pairs),'all_output_hashes_match':True,'summary':summary,'matched_host_ratios':matched,
 'page_read_bound':page_bound,'page_prototype_eligible':maxsaving>=.05,
 'page_gate':'Estimate only: even removing every redundant aligned page byte offers <5% I/O-byte reduction on all selected traces. Existing buffered cache can already merge these reads. No measured5% end-to-end opportunity; do not implement the gated page reader.'if maxsaving<.05 else'Requires timeline evidence of >=5% end-to-end opportunity before implementation.',
 'limits':['Direct mode rereads weight/scale pages per row and bypasses the OS cache; this is not predicted engine throughput.',
 'Buffered trials are naturally warm; validation reads after final repetitions also warm pages. No claim of filesystem-cold equivalence.',
 'Same offsets/returned bytes/worker counts are matched; host filesystem/kernel/controller/firmware/thermal differences remain.',
 'Latency quantiles are histogram upper bounds. SMART remains permission-denied; no device-fault diagnosis follows.',
 'Page-byte redundancy is not itself a latency bound; nonlinear tail effects require independent evidence.']}
(W/'results/storage-research-summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'trials':len(rows),'all_output_hashes_match':True,'matched_host_ratios':matched,'page_read_bound':page_bound,'page_prototype_eligible':result['page_prototype_eligible']},indent=2))
