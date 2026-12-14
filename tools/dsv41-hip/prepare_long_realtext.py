#!/usr/bin/env python3
"""Extend the frozen code corpus with distinct pinned source files; never repeat the prefix."""
import argparse,hashlib,json,random,subprocess
from pathlib import Path
from prepare_realtext import SOURCE,tokenize,write
from research_window import W

SIZES=(120000,250000,500000,1000000)
ROOT=Path(__file__).resolve().parents[2]

def prepare(seed,url):
    old=W/'benchmarks/realtext-v1/code'/str(seed)
    meta=json.loads((old/'corpus.json').read_text());assert meta['source_commit']==SOURCE
    output=W/'benchmarks/realtext-long-v1/code'/str(seed)
    if (output/'corpus.json').exists():
        saved=json.loads((output/'corpus.json').read_text())
        for n in SIZES:assert hashlib.sha256((output/f'{n}.json').read_bytes()).hexdigest()==saved['fixtures'][str(n)]
        return saved
    previous=json.loads((old/'full-tokens.json').read_text())
    ending='\n\nSummarize the collection in a short paragraph.\n'
    text=(old/'text.txt').read_text();assert text.endswith(ending)
    parts=[text[:-len(ending)]];total=len(parts[0]);used={r['path']for r in meta['members']}
    paths=subprocess.check_output(['git','ls-tree','-r','--name-only',SOURCE,'--','zig','tools'],cwd=ROOT,text=True).splitlines()
    paths=sorted(p for p in paths if p not in used and p.endswith(('.zig','.hip','.cpp','.c','.h','.hpp','.py','.sh')))
    random.Random(seed^0x51A7).shuffle(paths);added=[]
    for p in paths:
        data=subprocess.check_output(['git','show',SOURCE+':'+p],cwd=ROOT)
        part='\n\n--- '+p+' ---\n\n'+data.decode();parts.append(part);total+=len(part)
        added.append(dict(path=p,sha256=hashlib.sha256(data).hexdigest()))
        if total>=4200000:break
    text=''.join(parts)+ending;ids=tokenize(url,text)
    if len(ids)<max(SIZES)+128:raise RuntimeError('Distinct pinned source corpus is too short')
    prefix=min(len(previous)-128,262144-128)
    if ids[:prefix]!=previous[:prefix]:raise RuntimeError('Tokenizer changed the original frozen prefix')
    write(output/'text.txt',text.encode());write(output/'full-tokens.json',json.dumps(ids).encode())
    hashes={}
    for n in SIZES:
        selected=ids[:n-128]+previous[-128:];assert len(selected)==n
        raw=json.dumps(selected).encode();write(output/f'{n}.json',raw);hashes[str(n)]=hashlib.sha256(raw).hexdigest()
    result=dict(schema='strixfold-realtext-long/1',source_commit=SOURCE,seed=seed,full_tokens=len(ids),
        original_corpus_sha256=hashlib.sha256((old/'corpus.json').read_bytes()).hexdigest(),
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),added_members=added,fixtures=hashes,
        method='Original source-code prefix plus distinct additional pinned Zig/HIP/C/C++/Python/shell files. No whole-prefix repetition. Exact-token slices retain the original128 ending IDs. This is an extension corpus, not identical corpus coverage to4K–65K.')
    write(output/'corpus.json',json.dumps(result,indent=2).encode());return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=20261205);p.add_argument('--url',default='http://192.168.100.79:8081');a=p.parse_args()
    r=prepare(a.seed,a.url);print(json.dumps(dict(seed=r['seed'],full_tokens=r['full_tokens'],fixtures=r['fixtures'])))
