#!/usr/bin/env python3
"""Prepare read-only replay IDs from real prompts, checking the shipped Hasher fixtures."""
import argparse
from array import array
import hashlib
import json
from pathlib import Path
import re
import struct


def hashes(e,m,ids,start,n):
    result=[];mask=(1<<64)-1
    for pos in range(start,start+n):
        toks=[];blocked=False
        for shift in range(e['ngram']):
            token=ids[pos-shift]if pos>=shift else ids[0]
            src=m[token]if token>=0 else -1
            blocked=blocked or pos<shift or src<0
            toks.append(e['pad']if blocked else src)
        for layer in range(len(e['layers'])):
            rolling=toks[0]*e['multipliers'][layer][0]&mask
            for order in range(1,e['ngram']):
                rolling^=toks[order]*e['multipliers'][layer][order]&mask
                signed=rolling-(1<<64)if rolling>>63 else rolling
                for head in range(e['heads']):
                    col=(order-1)*e['heads']+head
                    result.append(signed%e['primes'][layer][col]+e['offsets'][layer][col])
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--ds-kit',type=Path,required=True);p.add_argument('--tables',type=Path,required=True);a=p.parse_args()
    a.output.mkdir()
    e=json.loads((a.ds_kit/'engram.json').read_text());m=json.loads((a.bundle/'dsv41_token_map.json').read_text())
    for case in e['cases']:
        got=hashes(e,m,case['ids'],case['start'],case['n'])
        assert got==case['rows'],case['name']
    tables={}
    for path in sorted(a.tables.glob('*.safetensors')):
        with path.open('rb')as f:
            size=struct.unpack('<Q',f.read(8))[0];assert size<16*1024**2
            header=json.loads(f.read(size))
        for name,data in header.items():
            match=re.search(r'layers\.(\d+)\.engram\.embed\.(weight|scale)$',name)
            if match:
                layer=int(match[1]);kind=match[2]
                assert data['dtype']in ('F8_E4M3','F8_E8M0','U8')
                tables.setdefault(layer,{})[kind]={'file':str(path),'offset':8+size+data['data_offsets'][0],
                                                  'rows':data['shape'][0],'width':data['shape'][1]}
    ids=json.loads(a.input.read_text());jobs=[]
    for window,start in enumerate([4096,32768,65536,131072]):
        n=2048;assert start+n<=len(ids)
        flat=hashes(e,m,ids,start,n)
        for layer_index,layer in enumerate(e['layers']):
            for rank in (0,1):
                local=array('q',(flat[(r*2+layer_index)*24+col]for r in range(n)for col in range(rank*12,(rank+1)*12)))
                data=local.tobytes();filename=f'window{window}-layer{layer}-rank{rank}.i64';(a.output/filename).write_bytes(data)
                jobs.append({'window':window,'start':start,'prompt_rows':n,'layer':layer,'rank_assignment':rank,
                             'ids_file':filename,'ids_sha256':hashlib.sha256(data).hexdigest(),'rows':len(local),
                             'unique_rows':len(set(local)),'table':tables[layer],
                             'workers':64 if (window+layer_index+rank)%2==0 else 16,
                             'policy':'normal'if (window+layer_index)%2==0 else 'random',
                             'first_mode':['original','sorted','dedup','striped'][(window+2*layer_index+rank)%4]})
    manifest={'input':str(a.input),'input_sha256':hashlib.sha256(a.input.read_bytes()).hexdigest(),
              'fixtures_checked':len(e['cases']),'jobs':jobs,
              'limits':'No cache eviction. Distinct windows and first-mode rotation do not ensure filesystem-cold or identically pressured runs. Both rank assignments replayed on this host to separate ngram mix from host hardware.'}
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'jobs':len(jobs),'fixtures_checked':len(e['cases']),
                      'unique_fraction_by_assignment':{str(r):[round(j['unique_rows']/j['rows'],3)for j in jobs if j['rank_assignment']==r]for r in (0,1)}}))
if __name__=='__main__':main()
