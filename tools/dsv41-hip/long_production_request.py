#!/usr/bin/env python3
"""Use the existing timer/SSE benchmark with a bounded long-request socket timeout."""
import argparse,json,urllib.request
from pathlib import Path
import prefill_bench

def main():
    p=argparse.ArgumentParser();p.add_argument('--fixture',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--label',required=True);p.add_argument('--timeout',type=float,required=True);a=p.parse_args()
    def post(url,path,body):
        req=urllib.request.Request(url+path,json.dumps(body).encode(),{'Content-Type':'application/json'})
        return urllib.request.urlopen(req,timeout=a.timeout)
    prefill_bench.post=post
    r=prefill_bench.run('http://192.168.100.79:8181',json.loads(a.fixture.read_text()),a.label,max_tokens=64)
    with a.output.open('x')as f:json.dump(r,f,indent=2)

if __name__=='__main__':main()
