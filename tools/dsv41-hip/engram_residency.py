#!/usr/bin/env python3
"""CPU-only original-row residency sampling: PROT_NONE mappings, no table reads/faults/cache advice."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import time
from prepare_engram_replay import hashes


def counters():
    return {k.removesuffix(':'):int(v)for k,v in (line.split()for line in Path('/proc/self/io').read_text().splitlines())}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--positions',default='0,4096,32768,65536')
    p.add_argument('--window',type=int,default=2048)
    a=p.parse_args();w=Path.home()/'tfp/prefill-optimization'
    kit=Path.home()/'models/tf-port/inputs-tp2-1m'
    e=json.loads((kit/'kit/engram.json').read_text());token_map=json.loads((kit/'dsv41_token_map.json').read_text())
    for case in e['cases']:assert hashes(e,token_map,case['ids'],case['start'],case['n'])==case['rows']
    metadata=json.loads((w/'benchmarks/engram-replay-v1/manifest.json').read_text())
    tables={job['layer']:job['table']for job in metadata['jobs']}
    source=a.input.read_bytes();ids=json.loads(source)
    libc=ctypes.CDLL(None,use_errno=True)
    libc.mmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_longlong];libc.mmap.restype=ctypes.c_void_p
    libc.mincore.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_ubyte)];libc.mincore.restype=ctypes.c_int
    libc.munmap.argtypes=[ctypes.c_void_p,ctypes.c_size_t];libc.munmap.restype=ctypes.c_int
    page=os.sysconf('SC_PAGE_SIZE');fds={};results=[]
    def resident(part,row):
        # Original metadata is portable by basename; files are the unchanged local originals on each rank.
        path=Path.home()/'models/tf-port/ds1017-1bae0e10'/Path(part['file']).name
        if path not in fds:
            fd=os.open(path,os.O_RDONLY|os.O_CLOEXEC)
            if os.fstat(fd).st_uid!=os.getuid():os.close(fd);raise RuntimeError('Residency answers require an owned file')
            fds[path]=fd
        assert 0<=row<part['rows']
        offset=part['offset']+row*part['width'];base=offset//page*page
        length=((offset-base+part['width']+page-1)//page)*page
        ptr=libc.mmap(None,length,0,2,fds[path],base) # PROT_NONE, MAP_PRIVATE, no population
        if ptr==ctypes.c_void_p(-1).value:raise OSError(ctypes.get_errno(),'mmap')
        try:
            vec=(ctypes.c_ubyte*(length//page))()
            if libc.mincore(ptr,length,vec):raise OSError(ctypes.get_errno(),'mincore')
            return all(v&1 for v in vec)
        finally:
            if libc.munmap(ptr,length):raise OSError(ctypes.get_errno(),'munmap')
    before=counters();start=time.monotonic_ns()
    try:
        for position in map(int,a.positions.split(',')):
            assert 0<=position and position+a.window<=len(ids)
            selected={layer:[]for layer in e['layers']}
            for at in range(8):
                index=position+at*(a.window-1)//7
                flat=hashes(e,token_map,ids,index,1)
                for j,layer in enumerate(e['layers']):
                    for head in range(16,24):selected[layer].append(flat[j*24+head])
            for layer,rows in selected.items():
                wr=sum(resident(tables[layer]['weight'],row)for row in rows)
                sr=sum(resident(tables[layer]['scale'],row)for row in rows)
                results.append(dict(position=position,layer=layer,sampled_rows=len(rows),weight_resident=wr,scale_resident=sr))
    finally:
        for fd in fds.values():os.close(fd)
    end=time.monotonic_ns();after=counters()
    print(json.dumps(dict(schema='strixfold-engram-residency/1',host=os.uname().nodename,input_sha256=hashlib.sha256(source).hexdigest(),
        query_and_hash_milliseconds=(end-start)/1e6,process_physical_read_delta=after['read_bytes']-before['read_bytes'],records=results,
        limits='Residency is a transient snapshot, not future latency or a delegation decision. Includes Python/hash overhead; no table contents read, populated, prefetched, advised or evicted.')),flush=True)


if __name__=='__main__':main()
