#!/usr/bin/env python3
"""Deterministic synthetic image probe; no user images or external image services."""
import argparse
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
from types import SimpleNamespace
import zlib

W = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('serve_qual', W / 'qual/serve_qual.py')
Q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Q)


def png(size=128):
    def chunk(t, data):
        return struct.pack('!I',len(data))+t+data+struct.pack('!I',zlib.crc32(t+data))
    rows = (b'\0'+bytes((240,20,20))*size)*size
    return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',size,size,8,2,0,0,0))
            +chunk(b'IDAT',zlib.compress(rows))+chunk(b'IEND',b''))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--url',default='http://192.168.100.79:8181')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--boundary',action='store_true')
    args=p.parse_args()
    Q.A=SimpleNamespace(url=args.url,model='DeepSeek V4.1 Flash',drafts=1)
    checks=[]
    cases=[(128,'')]+([(1344,'note '*3500)] if args.boundary else [])
    for size,filler in cases:
        data=png(size)
        question={'type':'text','text':'What is the dominant color of this image? Answer with one word.'}
        picture={'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(data).decode()}}
        content=[{'type':'text','text':filler},picture,question] if filler else [question,picture]
        messages=[{'role':'user','content':content}]
        response=Q.chat(messages,thinking=False,max_tokens=16)
        passed=response['status']==200 and 'red' in (response.get('content') or '').lower()
        if filler:
            passed=passed and (response.get('usage') or {}).get('prompt_tokens',0)>4096
        checks.append({'size':size,'passed':passed,'image_sha256':hashlib.sha256(data).hexdigest(),'response':response})
    passed=all(c['passed'] for c in checks)
    out={'schema':'strixfold-vision-check/2','passed':passed,'checks':checks}
    args.output.write_text(json.dumps(out,indent=2))
    print(json.dumps(out),flush=True)
    if not passed:
        raise SystemExit(1)


if __name__=='__main__':
    main()
