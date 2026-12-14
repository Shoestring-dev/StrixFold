#!/usr/bin/env python3
"""Clock-aligned per-rank interval attribution; never sum overlapping observations."""
import argparse
import collections
import csv
import json
from pathlib import Path
import re
import struct
import statistics
from research_window import W

LAYOUT=struct.Struct('<QQQQIIII')
KINDS={i+1:k for i,k in enumerate(('gather_begin','rdma_stage_queued','rdma_ready_seen','rdma_posted','rdma_send_done','rdma_recv_done','rdma_done','tcp_fallback','gpu_wait_begin','gpu_ready_seen','tcp_exchange_begin','tcp_exchange_done','upload_queued','consume_queued','tcp_peer_seen','bulk_stage_queued','bulk_direct','bulk_ready_posted','bulk_peer_ready','bulk_write_posted','bulk_send_done','bulk_recv_done','bulk_done','bulk_end_enter','bulk_tile_ready'))}

def decode(path,rank):
 data=path.read_bytes()
 if data[:8]!=b'TFPT0001' or(len(data)-8)%LAYOUT.size:raise ValueError('Incomplete/unknown host trace')
 out=[]
 for raw in LAYOUT.iter_unpack(data[8:]):
  ns,seq,size,value,site,part,rr,kind=raw
  if rr!=rank or not seq or kind not in KINDS:raise ValueError('Invalid rank/sequence/kind')
  out.append(dict(ns=ns,seq=seq,bytes=size,value=value,site=site,part=part,rank=rr,kind=KINDS[kind]))
 return out

def merge(xs):
 out=[]
 for a,b in sorted(xs):
  if b<=a:continue
  if out and a<=out[-1][1]:out[-1]=(out[-1][0],max(b,out[-1][1]))
  else:out.append((a,b))
 return out

def intersect(a,b):
 a,b=merge(a),merge(b);out=[];i=j=0
 while i<len(a)and j<len(b):
  lo,hi=max(a[i][0],b[j][0]),min(a[i][1],b[j][1])
  if hi>lo:out.append((lo,hi))
  if a[i][1]<b[j][1]:i+=1
  else:j+=1
 return out

def complement(xs,start,end):
 out=[];at=start
 for a,b in merge(xs):
  a,b=max(a,start),min(b,end)
  if b<=a:continue
  if a>at:out.append((at,a))
  at=max(at,b)
 if at<end:out.append((at,end))
 return out

def seconds(xs):return sum(b-a for a,b in merge(xs))/1e9

def overlapping(xs):
 events=sorted([(a,1)for a,b in xs if b>a]+[(b,-1)for a,b in xs if b>a])
 active=peak=0;last=None;out=[]
 for at,delta in events:
  if last is not None and active>=2 and at>last:out.append((last,at))
  active+=delta;peak=max(peak,active);last=at
 return merge(out),peak

def category(name):
 if 'pf_experts_gu'in name:return'expert_gate_up'
 if 'pf_experts_down'in name:return'expert_down'
 if 'pf_experts_'in name:return'expert_prepare_combine'
 if 'exl3_gemm'in name:return'dense_exl3_gemm'
 if any(x in name for x in ('index','topk','candidate')):return'index_selection'
 if 'coll_stage'in name:return'collective_stage'
 if any(x in name for x in ('attn','rope','fp4','compress')):return'attention_and_kv'
 if 'coll_collect'in name:return'collective_consume_including_wait'
 return'other'

def analyze(run):
 c0=json.loads((W/'profiles'/(run+'-clock.json')).read_text());c1=json.loads((W/'profiles'/(run+'-clock-end.json')).read_text())
 epsilon=max(c0['roundtrip_ns'],c1['roundtrip_ns'])//2
 d0=c0['monotonic_ns']-c0['local_midpoint_monotonic_ns'];d1=c1['monotonic_ns']-c1['local_midpoint_monotonic_ns']
 def map_time(ns):return ns+d0+(d1-d0)*(ns-c0['local_midpoint_monotonic_ns'])//(c1['local_midpoint_monotonic_ns']-c0['local_midpoint_monotonic_ns'])
 host={rank:decode(W/'profiles'/(run+f'-rank{rank}.bin'),rank)for rank in (0,1)}
 cutoff=map_time(json.loads((W/'profiles'/(run+'-trace-cutoff.json')).read_text())['local_monotonic_ns'])
 for rank in (0,1):
  log=(W/'profiles'/(run+f'-rank{rank}.log')).read_text();status=re.findall(r'prefill_trace_status rank=\d+ written=(\d+) dropped=(\d+) failed=(\d+)',log)
  if not status or int(status[-1][0])!=len(host[rank]) or any(int(v)for v in status[-1][1:]):raise ValueError('Missing/dropped/failed host trace')
  for r in host[rank]:
   if rank==1:r['ns']=map_time(r['ns'])
  host[rank]=[r for r in host[rank]if r['ns']<cutoff]
 begins=[{r['seq']:(r['site'],r['bytes'])for r in host[rank]if r['kind']=='gather_begin'}for rank in(0,1)]
 if begins[0]!=begins[1]:raise ValueError('Ranks have different collective identities')
 by={rank:collections.defaultdict(dict)for rank in(0,1)}
 for rank in(0,1):
  for r in host[rank]:by[rank][(r['seq'],r['part'])][r['kind']]=r
 requests=[]
 for path in sorted((W/'results').glob(run+'-*.jsonl')):
  for line in path.read_text().splitlines():
   r=json.loads(line)
   if'engine_prefill_seconds'in r:requests.append(r)
 out=[]
 for req in requests:
  local=req['wall_start_ns']-(c0['local_wall_ns']-c0['local_monotonic_ns'])
  end=map_time(local+int(req['ttft_seconds']*1e9));start=end-int(req['engine_prefill_seconds']*1e9)
  engram_joins={rank:[]for rank in(0,1)};engram_reads={rank:[]for rank in(0,1)}
  for rank in(0,1):
   for line in(W/'profiles'/(run+f'-rank{rank}.log')).read_text().splitlines():
    if 'prefill_io 'not in line:continue
    f={k:int(v)for k,v in re.findall(r'(\w+)=(\d+)',line)}
    a,b=f['begin_ns'],f['end_ns']
    if rank==1:a,b=map_time(a),map_time(b)
    pair=(max(start,a),min(end,b))
    if'prefill_io join 'in line:engram_joins[rank].append(pair)
    if'prefill_io read 'in line:engram_reads[rank].append(pair)
  all_joins=engram_joins[0]+engram_joins[1]
  ranks={}
  for rank in(0,1):
   kernels=[];copies=[];consume=[];cost=collections.defaultdict(float)
   for path in(W/'profiles'/run/f'rank{rank}').rglob('*kernel_trace.csv'):
    with path.open()as f:
     for r in csv.DictReader(f):
      a,b=int(r['Start_Timestamp']),int(r['End_Timestamp'])
      if rank==1:a,b=map_time(a),map_time(b)
      a,b=max(start,a),min(end,b)
      if b>a:
       kernels.append((a,b));cost[category(r['Kernel_Name'])]+=(b-a)/1e9
       if'coll_collect'in r['Kernel_Name']:consume.append((a,b))
   if not kernels:raise ValueError(f'No rank{rank} GPU kernel timestamps')
   for path in(W/'profiles'/run/f'rank{rank}').rglob('*memory_copy_trace.csv'):
    with path.open()as f:
     for r in csv.DictReader(f):
      a,b=int(r['Start_Timestamp']),int(r['End_Timestamp'])
      if rank==1:a,b=map_time(a),map_time(b)
      a,b=max(start,a),min(end,b)
      if b>a:copies.append((a,b))
   idle=complement(kernels+copies,start,end);no_kernel=complement(kernels,start,end)
   peer_not_submitted=[];both_submitted=[];host_event_waits=[];transport=[]
   for key,events in by[rank].items():
    peer=by[1-rank].get(key,{})
    for begin,done in(('rdma_posted','rdma_done'),('tcp_exchange_begin','tcp_exchange_done'),('bulk_ready_posted','bulk_done')):
     if begin not in events or done not in events or begin not in peer:continue
     a,b=events[begin]['ns'],events[done]['ns'];pb=peer[begin]['ns']
     transport.append((max(start,a),min(end,b)))
     peer_not_submitted.append((max(start,a),min(end,b,pb-epsilon)))
     both_submitted.append((max(start,a,pb+epsilon),min(end,b)))
    if'gpu_wait_begin'in events and'gpu_ready_seen'in events:
     host_event_waits.append((max(start,events['gpu_wait_begin']['ns']),min(end,events['gpu_ready_seen']['ns'])))
   bulk_intervals=[];bulk_both_submitted=[]
   for key,events in by[rank].items():
    if 'bulk_ready_posted'in events and 'bulk_done'in events:
     a,b=max(start,events['bulk_ready_posted']['ns']),min(end,events['bulk_done']['ns'])
     if b>a:bulk_intervals.append((a,b))
     peer=by[1-rank].get(key,{})
     if 'bulk_ready_posted'in peer:
      a=max(a,peer['bulk_ready_posted']['ns']+epsilon)
      if b>a:bulk_both_submitted.append((a,b))
   overlap,peak=overlapping(bulk_intervals)
   both_overlap,both_peak=overlapping(bulk_both_submitted)
   ranks[rank]={'two_bulk_both_ranks_submitted_union_s':seconds(both_overlap),'idle_with_two_bulk_both_ranks_submitted_s':seconds(intersect(idle,both_overlap)),'peak_bulk_both_ranks_submitted':both_peak,'two_bulk_ready_union_s':seconds(overlap),'idle_with_two_bulk_ready_s':seconds(intersect(idle,overlap)),'peak_bulk_ready':peak,'kernel_union_s':seconds(kernels),'kernel_and_copy_union_s':seconds(kernels+copies),'idle_s':seconds(idle),
    'kernel_category_s':dict(cost),'no_kernel_while_copy_s':seconds(intersect(no_kernel,copies)),
    'idle_before_peer_submission_s':seconds(intersect(idle,peer_not_submitted)),
    'idle_with_both_ranks_submitted_s':seconds(intersect(idle,both_submitted)),
    'idle_during_host_gpu_event_wait_s':seconds(intersect(idle,host_event_waits)),
    'engram_join_union_s':seconds(engram_joins[rank]),'engram_read_union_s':seconds(engram_reads[rank]),
    'idle_during_any_rank_engram_join_s':seconds(intersect(idle,all_joins)),
    'collective_consume_union_s':seconds(consume),
    'collective_consume_before_peer_submission_s':seconds(intersect(consume,peer_not_submitted)),
    'collective_consume_with_both_submitted_s':seconds(intersect(consume,both_submitted)),
    'transport_host_interval_union_s':seconds(transport)}
  bulk_latency={};payloads=collections.Counter()
  for rank in(0,1):
   gaps=collections.defaultdict(list)
   for key,events in by[rank].items():
    if key[1]!=0 or 'gather_begin'not in events:continue
    begin=events['gather_begin']
    if not start<=begin['ns']<end or not('bulk_direct'in events or 'bulk_stage_queued'in events):continue
    if rank==0:payloads[begin['bytes']]+=1
    for lo,hi,name in(('gather_begin','bulk_end_enter','begin_to_end_enter_s'),('bulk_ready_posted','bulk_write_posted','ready_to_first_write_s'),('bulk_end_enter','bulk_done','end_enter_to_done_s')):
     if lo in events and hi in events:gaps[name].append(max(0,events[hi]['ns']-events[lo]['ns'])/1e9)
   bulk_latency[rank]={name:dict(count=len(values),sum=sum(values),median=statistics.median(values),max=max(values))for name,values in gaps.items()}
  traffic=collections.defaultdict(lambda:{'count':0,'bytes':0})
  fallbacks={r['seq']for r in host[0]if r['kind']=='tcp_fallback'}
  staged={r['seq']for r in host[0]if r['kind']=='bulk_stage_queued'}
  direct={r['seq']for r in host[0]if r['kind']=='bulk_direct'}
  for event in host[0]:
   if event['kind']=='gather_begin'and start<=event['ns']<end:
    route='tcp_fallback'if event['seq']in fallbacks else'bulk_dma'if event['seq']in staged else'bulk_dmabuf'if event['seq']in direct else'rdma'
    traffic[route]['count']+=1;traffic[route]['bytes']+=event['bytes']
  out.append({'bulk_payload_histogram_rank0':dict(payloads),'bulk_host_timing':bulk_latency,'logical_collective_payload_by_route_rank0':dict(traffic),'tokens':req['prompt_tokens'],'label':req['label'],'engine_prefill_s':req['engine_prefill_seconds'],'ttft_s':req['ttft_seconds'],'ranks':ranks})
 result={'run':run,'collectives_matched':len(begins[0]),'clock_offset_drift_ns':d1-d0,'cross_rank_midpoint_uncertainty_ns':epsilon,'start_end_roundtrip_ns':[c0['roundtrip_ns'],c1['roundtrip_ns']],'requests':out,
 'limits':'End-entry to done waits are clamped to zero when a worker finishes before end entry. Two-bulk-ready overlap counts local READY-to-done intervals. The both-ranks-submitted variant also requires peer READY with clock uncertainty margin. Neither is pure wire activity or automatically removable idle. Both-submitted intervals include network/protocol/CPU polling, not pure wire time. Host observations are not GPU completion timestamps. Intersections can overlap; never sum them as exclusive phases. Client SSE timing bounds retain boundary uncertainty. Instrumented runs are not acceptance throughput.'}
 (W/'results'/(run+'-pipeline.json')).write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();print(json.dumps(analyze(a.run),indent=2))
