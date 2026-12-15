#!/usr/bin/env python3
"""Explain retained shared-latency observations using interior passive samples; no live requests."""
import argparse,json,statistics
from pathlib import Path
from dma_request_resources import process,pairs
from research_window import W


def disks(sample):
 out={}
 for line in sample['diskstats'].splitlines():
  p=line.split()
  if p[2].startswith('nvme')and'p'not in p[2][4:]:out[p[2]]=list(map(int,p[3:]))
 return out


def main():
 p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args()
 samples={host:[json.loads(l)for l in(W/'profiles'/(a.run+'-'+host+'.jsonl')).read_text().splitlines()]for host in('andromeda','vivian')}
 rows=[]
 for mode in('A','B'):
  for line in(W/'results'/(a.run+'-'+mode+'-short.jsonl')).read_text().splitlines():
   r=json.loads(line);end=r['event_times_monotonic'][0];start=end-r['ttft_seconds']
   offset=samples['andromeda'][0]['wall_ns']-samples['andromeda'][0]['monotonic_ns']
   for host,stream in samples.items():
    ss=[s for s in stream if start*1e9+offset<s['wall_ns']<end*1e9+offset]
    if len(ss)<2:continue
    ia,ib=process(ss[0]),process(ss[-1]);da,db=disks(ss[0]),disks(ss[-1]);stats={}
    for device in da.keys()&db.keys():
     d=[y-x for x,y in zip(da[device],db[device])]
     stats[device]=dict(read_count=d[0],read_mib=d[2]*512/2**20,mean_read_await_ms=d[3]/d[0]if d[0]else None,io_busy_ms=d[9],weighted_io_ms=d[10])
    busy=[float(g['gpu_busy_percent'])for s in ss for g in s['gpu'].values()if g.get('gpu_busy_percent')is not None]
    clocks=[int(g['hwmon']['freq1_input'])/1e6 for s in ss for g in s['gpu'].values()if g.get('hwmon',{}).get('freq1_input')]
    rows.append(dict(mode=mode,host=host,tokens=r['prompt_tokens'],case=r['case'],ttft_seconds=r['ttft_seconds'],samples=len(ss),
     process_read_mib=(ib.get('read_bytes',0)-ia.get('read_bytes',0))/2**20,gpu_busy_mean_percent=statistics.mean(busy)if busy else None,
     gpu_clock_mean_mhz=statistics.mean(clocks)if clocks else None,disks=stats))
 report=dict(run=a.run,records=rows,limits='Interior1s samples; short requests can have few samples. Cross-host wall-clock alignment only; disk queue counters aggregate concurrent I/O. This is evidence of an I/O-stalled interval, not a causal estimate of cadence effects or hardware replacement gains.')
 target=W/'results'/(a.run+'-io-attribution.json')
 with target.open('x')as out:json.dump(report,out,indent=2)
 print(json.dumps(dict(output=str(target),records=len(rows))))

if __name__=='__main__':main()
