#!/usr/bin/env python3
"""Read-only validation of completed long-context evidence and visible kernel logs."""
import datetime,gzip,hashlib,json,re,subprocess,sys
from pathlib import Path
W=Path.home()/'tfp/prefill-optimization'
S=W/'worktree/tools/dsv41-hip'
sys.path.insert(0,str(S))
from long_production_results import report
from dma_request_resources import pairs
snapshot=S/'performance/snapshots/original19e-to7c-long-20261206-final'
out=S/'performance/validation/long-comparison-20261206'
out.mkdir(parents=True,exist_ok=False)
comparison=json.loads((snapshot/'comparison.json').read_text())
assert report(snapshot)==comparison
assert not comparison['pending_blocks'] and len(comparison['runs'])==24
assert [c['tokens'] for c in comparison['cases']]==[120000,250000,500000,1000000]
assert all(m['samples']==2 for c in comparison['cases'] for m in c['modes'].values())
identities={};timed=[];windows=[];events=[];negative=[]
selected=('err','retry','retrans','discard','drop','timeout','invalid','out_of_buffer','out_of_sequence','icrc','link_downed','duplicate_request')
for run in comparison['runs']:
 summary=json.loads((snapshot/'results'/(run+'-summary.json')).read_text())
 row=json.loads((snapshot/'results'/summary['request_file']).read_text())
 receipt=json.loads((snapshot/'receipts'/(run+'-window.json')).read_text())
 assert receipt.get('finished') and receipt.get('restored') and not any(receipt.get(k) for k in ('work_error','recovery_errors','resource_error'))
 assert row['cached_tokens']==0 and row['uncached_tokens']==summary['tokens']
 key=str(summary['tokens']);identities.setdefault(key,[]).append(dict(run=run,input_sha256=summary['input_sha256'],token_ids_sha256=summary['token_ids_sha256'],full_final_fp32_sha256=summary['vocabulary']['sha256']))
 resources=json.loads((snapshot/'results'/(run+'-resources.json')).read_text())['records']
 assert len(resources)==2
 timed.extend(resources)
 end=row['wall_start_ns']+round(row['ttft_seconds']*1e9);start=end-round(row['engine_prefill_seconds']*1e9)
 for host in ('andromeda','vivian'):
  samples=[json.loads(x) for x in gzip.decompress((snapshot/'profiles'/(run+'-'+host+'.jsonl.gz')).read_bytes()).decode().splitlines()]
  assert len(samples)>2
  vm0,vm1=pairs(samples[0]['vmstat']),pairs(samples[-1]['vmstat'])
  windows.append(dict(run=run,host=host,samples=len(samples),mem_available_min_gib=min(s['memory']['MemAvailable']for s in samples)/2**30,swapin_pages=vm1.get('pswpin',0)-vm0.get('pswpin',0),swapout_pages=vm1.get('pswpout',0)-vm0.get('pswpout',0)))
  for a,b in zip(samples,samples[1:]):
   for dev,cs in b['rdma'].items():
    for k,v in cs.items():
     if not any(x in k.lower() for x in selected) or k not in a['rdma'].get(dev,{}):continue
     delta=v-a['rdma'][dev][k]
     if not delta:continue
     event=dict(run=run,host=host,device=dev,counter=k,delta=delta,sample_start_ns=a['wall_ns'],sample_end_ns=b['wall_ns'],overlaps_approximate_prefill=a['wall_ns']<end and b['wall_ns']>start,response_end_distance_seconds=min(abs(a['wall_ns']-end),abs(b['wall_ns']-end))/1e9)
     (events if delta>0 else negative).append(event)
for n,rows in identities.items():
 assert len(rows)==6
 for k in ('input_sha256','token_ids_sha256','full_final_fp32_sha256'):assert len({r[k]for r in rows})==1,(n,k)
result=dict(schema='strixfold-long-context-validation/1',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),completed_windows=24,host_windows=len(windows),cross_process_equality=identities,all_output_ids_and_full_final_logits_equal=True,timed_prefill_resources=timed,timed_resource_error_rows=sum(bool(r['rdma_error_deltas'])for r in timed),full_windows=windows,mem_available_min_gib=min(r['mem_available_min_gib']for r in windows),full_window_swapin_pages=sum(r['swapin_pages']for r in windows),full_window_swapout_pages=sum(r['swapout_pages']for r in windows),full_window_counter_events=events,negative_counter_deltas=negative,limits='One-second system samples and approximate cross-host wall-clock/request boundaries. Full windows include startup/recovery; swap is OS-global. Overlapping counters are not exclusive critical-path phases. CQ/flush increments are retained, including possible response-tail overlap; no blanket zero-lifecycle-error claim.')
(out/'resources-and-equality.json').write_text(json.dumps(result,indent=2)+'\n')
program="""import datetime,json,re,subprocess
r=subprocess.run(['journalctl','-k','--since','2026-12-06 19:35:00 UTC','--no-pager'],text=True,capture_output=True,timeout=40)
p=re.compile(r'amdgpu.*(fault|violation|reset|timeout|error)|memory aperture|oom-kill|Out of memory|mlx5.*(error|timeout|fail)',re.I)
print(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),since='2026-12-06 19:35:00 UTC',returncode=r.returncode,stderr=r.stderr,matching_lines=[x for x in r.stdout.splitlines()if p.search(x)],visible_lines=len(r.stdout.splitlines()))))
"""
journals={}
for host in ('andromeda','vivian'):
 cmd=['python3','-']if host=='andromeda'else['ssh','-o','BatchMode=yes','node0','python3','-']
 r=subprocess.run(cmd,input=program,text=True,capture_output=True,check=True,timeout=50)
 journals[host]=json.loads(r.stdout)
 assert journals[host]['returncode']==0 and not journals[host]['stderr']
(out/'kernel-review.json').write_text(json.dumps(journals,indent=2)+'\n')
(out/'control-checks.json').write_bytes((W/'results/long-comparison-control-checks-20261206.json').read_bytes())
(out/'collect_validation.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps(dict(completed_windows=24,host_windows=len(windows),timed_error_rows=result['timed_resource_error_rows'],min_available_gib=result['mem_available_min_gib'],swapin=result['full_window_swapin_pages'],swapout=result['full_window_swapout_pages'],lifecycle_counter_events=len(events),lifecycle_counter_names=sorted({r['counter']for r in events}),approximate_prefill_overlap_events=sum(r['overlaps_approximate_prefill']for r in events),kernel_matches={h:len(r['matching_lines'])for h,r in journals.items()},negative_counter_deltas=len(negative))))
