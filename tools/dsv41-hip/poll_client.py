#!/usr/bin/env python3
"""Interleaved cadence controls; fixed-width files on both hosts and explicit filesystem warmups."""
import argparse,hashlib,json,os,shlex,subprocess,threading,time,urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shared_ttft import stream
from research_window import W


def set_poll(relative,value):
 data=f'{value:02}'.encode();path=Path.home()/relative
 fd=os.open(path,os.O_RDWR)
 try:
  if os.fstat(fd).st_size!=2 or os.pwrite(fd,data,0)!=2:raise RuntimeError('Private cadence write failed')
 finally:os.close(fd)
 program=('import os;from pathlib import Path;p=Path.home()/'+repr(relative)+';f=os.open(p,os.O_RDWR);'
  'assert os.fstat(f).st_size==2;assert os.pwrite(f,'+repr(data)+',0)==2;os.close(f)')
 subprocess.run(['ssh','-o','BatchMode=yes','node0','python3 -c '+shlex.quote(program)],check=True,timeout=15)


def main():
 p=argparse.ArgumentParser();p.add_argument('--url',default='http://192.168.100.79:8181')
 p.add_argument('--label',required=True);p.add_argument('--control-relative',required=True)
 p.add_argument('--value',type=int,choices=(10,25),required=True)
 p.add_argument('--cases',type=int,choices=(6,12,24),default=12)
 p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if not a.control_relative.startswith('tfp/prefill-optimization/config/')or'..'in a.control_relative:raise ValueError('Private relative control required')
 common=dict(model='DeepSeek V4.1 Flash',temperature=0,thinking=False,draft=True,return_token_ids=True,stream=True,stream_options=dict(include_usage=True))
 records=[]
 with a.output.open('x')as output:
  def request(n,case,value,warmup,kind,max_tokens=32):
   set_poll(a.control_relative,value)
   fixture=W/'benchmarks/realtext-v1/short'/str(n)/f'{case:02}.json';ids=json.loads(fixture.read_text())
   start_mono=time.monotonic();start_wall=time.time_ns()
   r=stream(a.url,common|dict(prompt=ids,max_tokens=max_tokens,ignore_eos=kind=='solo_decode'))
   if r['usage'].get('prompt_tokens')!=n or r['usage'].get('prompt_tokens_details',{}).get('cached_tokens')!=0 or not r['token_ids_sha256']:raise RuntimeError('Missing uncached exact accounting')
   seconds=r['runtime']['prefill_seconds'];times=r['event_times_monotonic']
   r.update(schema='strixfold-poll-crossover/1',resource_run=a.label,stage=kind,mode='A'if value==0 else'B',poll_us=value,
    prompt_tokens=n,uncached_tokens=n,cached_tokens=0,case=case,warmup=warmup,wall_start_ns=start_wall,start_monotonic=start_mono,
    engine_prefill_seconds=seconds,engine_prefill_tps=n/seconds,fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
    solo_decode_tps=(r['usage']['completion_tokens']-1)/(times[-1]-times[0])if len(times)>1 else None)
   output.write(json.dumps(r)+'\n');output.flush();records.append(r)
   print(json.dumps(dict(stage=kind,n=n,case=case,poll_us=value,warmup=warmup,ttft=r['ttft_seconds'])),flush=True)
   return r
  ready,stop=threading.Event(),threading.Event();ids=json.loads((W/'benchmarks/realtext-v1/short/512/00.json').read_text());set_poll(a.control_relative,0)
  with ThreadPoolExecutor(max_workers=1)as pool:
   future=pool.submit(stream,a.url,common|dict(prompt=ids,max_tokens=16384,ignore_eos=True),ready,stop)
   try:
    if not ready.wait(30):raise RuntimeError('Background decode did not start')
    for n in(512,4096):
     for case in range(a.cases):
      request(n,case,0,True,'shared_short')
      modes=(0,a.value)if case%4 in(0,3)else(a.value,0)
      pair=[request(n,case,v,False,'shared_short')for v in modes]
      if any(r['token_ids_sha256']!=pair[0]['token_ids_sha256']for r in pair):raise RuntimeError('Exact short outputs changed')
      if future.done():raise RuntimeError('Background decoder ended early')
   finally:
    stop.set();background=future.result(timeout=30)
    a.output.with_suffix('.background.json').write_text(json.dumps(background,indent=2))
  bg=background['event_times_monotonic']
  for r in records:
   start=r['start_monotonic'];end=r['event_times_monotonic'][0]
   r['background_max_gap_seconds']=max((y-x for x,y in zip(bg,bg[1:])if y>start and x<end),default=0)
  deadline=time.monotonic()+10
  while True:
   with urllib.request.urlopen(a.url+'/health',timeout=5)as response:h=json.load(response)
   if not h['live']['connections']and not h['live']['waiting']:break
   if time.monotonic()>deadline:raise RuntimeError('Background request did not retire before solo decode')
   time.sleep(.05)
  for case in range(6):
   modes=(0,a.value)if case%4 in(0,3)else(a.value,0)
   pair=[request(512,case,v,False,'solo_decode',256)for v in modes]
   if pair[0]['token_ids_sha256']!=pair[1]['token_ids_sha256']:raise RuntimeError('Exact decode outputs changed')
 # Preserve append-only raw records above; a separate analysis file adds background-gap associations.
 a.output.with_suffix('.records.json').write_text(json.dumps(records,indent=2))
 set_poll(a.control_relative,0)

if __name__=='__main__':main()
