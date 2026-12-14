#!/usr/bin/env python3
"""Standalone exact-output HIP index test/timer; standard library only, GPU lock required.

Loads immutable modules through HIP. Uses bitwise original-vs-candidate comparisons,
CPU float64 finite-input bounds, row/split invariance, masks, index tie bits,
tile maxima and allocation guards. Event timings exclude generation/copies/checks.
"""
import argparse
from array import array
import ctypes as C
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import struct
import time

SYMBOL='tf_ds_aux_index_rows_h32_d128'
class Args(C.Structure):
    _fields_=[(n,C.c_uint64)for n in 'q k ks w vis out tmax'.split()]+[(n,C.c_int32)for n in 'rows n nt flags'.split()]
assert C.sizeof(Args)==72

class Hip:
    def __init__(self):
        self.lib=C.CDLL('/opt/rocm/10.1.0/lib/libamdhip64.so')
        signatures={
          'hipInit':[C.c_uint],'hipSetDevice':[C.c_int],'hipFree':[C.c_void_p],
          'hipMalloc':[C.POINTER(C.c_void_p),C.c_size_t],
          'hipMemcpy':[C.c_void_p,C.c_void_p,C.c_size_t,C.c_int],
          'hipMemset':[C.c_void_p,C.c_int,C.c_size_t],
          'hipDeviceSynchronize':[],
          'hipModuleLoad':[C.POINTER(C.c_void_p),C.c_char_p],
          'hipModuleGetFunction':[C.POINTER(C.c_void_p),C.c_void_p,C.c_char_p],
          'hipModuleUnload':[C.c_void_p],
          'hipModuleLaunchKernel':[C.c_void_p,*([C.c_uint]*7),C.c_void_p,C.POINTER(C.c_void_p),C.c_void_p],
          'hipModuleOccupancyMaxActiveBlocksPerMultiprocessor':[C.POINTER(C.c_int),C.c_void_p,C.c_int,C.c_size_t],
          'hipEventCreate':[C.POINTER(C.c_void_p)],'hipEventRecord':[C.c_void_p,C.c_void_p],
          'hipEventSynchronize':[C.c_void_p],'hipEventElapsedTime':[C.POINTER(C.c_float),C.c_void_p,C.c_void_p],
          'hipEventDestroy':[C.c_void_p]}
        for n,s in signatures.items():
            f=getattr(self.lib,n);f.argtypes=s;f.restype=C.c_int
        self.call('hipInit',0);self.call('hipSetDevice',0);self.call('hipFree',None)
        self.buffers=[];self.modules=[];self.events=[]
    def call(self,n,*args):
        rc=getattr(self.lib,n)(*args)
        if rc:raise RuntimeError(f'{n}: HIP error {rc}')
    def buffer(self,size,data=None):
        p=C.c_void_p();self.call('hipMalloc',C.byref(p),size+512)
        self.buffers.append(p);self.call('hipMemset',p,0xA5,size+512)
        ptr=p.value+256
        if data is not None:
            src=C.create_string_buffer(data)
            self.call('hipMemcpy',ptr,src,len(data),1)
        return (p,ptr,size)
    def download(self,b):
        out=C.create_string_buffer(b[2]);self.call('hipMemcpy',out,b[1],b[2],2);return out.raw
    def guards(self,b):
        for offset in (0,b[2]+256):
            out=C.create_string_buffer(256);self.call('hipMemcpy',out,b[0].value+offset,256,2)
            assert out.raw==bytes([0xA5])*256,'allocation guard overwritten'
    def load(self,spec):
        p=Path(spec['object']);m=C.c_void_p();self.call('hipModuleLoad',C.byref(m),str(p).encode());self.modules.append(m)
        fn=C.c_void_p();self.call('hipModuleGetFunction',C.byref(fn),m,SYMBOL.encode())
        blocks=C.c_int();self.call('hipModuleOccupancyMaxActiveBlocksPerMultiprocessor',C.byref(blocks),fn,spec['threads'],0)
        return dict(spec,fn=fn,resident_blocks=blocks.value,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    def launch(self,v,a,splits):
        params=(C.c_void_p*1)(C.cast(C.pointer(a),C.c_void_p))
        groups=(a.rows+v['rows_per_group']-1)//v['rows_per_group']
        self.call('hipModuleLaunchKernel',v['fn'],groups,splits,1,v['threads'],1,1,0,None,params,None)
    def event(self):
        e=C.c_void_p();self.call('hipEventCreate',C.byref(e));self.events.append(e);return e
    def release_buffers(self):
        self.call('hipDeviceSynchronize')
        for p in self.buffers:self.call('hipFree',p)
        self.buffers.clear()
    def close(self):
        self.release_buffers()
        for e in self.events:self.call('hipEventDestroy',e)
        for m in reversed(self.modules):self.call('hipModuleUnload',m)


def make_inputs(rows,n,seed=404,edges=False,query_qd=False):
    rng=random.Random(seed+rows+n)
    # Exactly representable finite BF16 values, mixed signs and zero.
    values=[0x0000,0x3D80,0x3E00,0x3E80,0x3F00,0x3F40,0x3F80,0xBD80,0xBE80,0xBF00,0x3EF3,0x3F35,0xBE4B,0xBF17]
    if query_qd:
        # Production fp4QdP2 stores quantize/dequantize results as BF16, not packed FP4 queries.
        # One common power-of-two scale per 32 elements; q still has an 8192-byte row stride.
        fp4=(0x0000,0x3F00,0x3F80,0x3FC0,0x4000,0x4040,0x4080,0x40C0)
        quantized=array('H')
        for _ in range(rows*32*128//32):
            offset=(rng.choice((122,125,127,129,132))-127)<<7
            for _ in range(32):
                code=rng.randrange(16);magnitude=code&7
                quantized.append((fp4[magnitude]+(offset if magnitude else 0))|((code&8)<<12))
        q=quantized.tobytes()
    else:q=array('H',(rng.choice(values)for _ in range(rows*32*128))).tobytes()
    w=array('H',(rng.choice(values)for _ in range(rows*32))).tobytes()
    codes=rng.randbytes(n*64)
    scales=rng.randbytes(n*4).translate(bytes(118+i%7 for i in range(256)))
    if edges:scales=bytes([0,1,2,120,252,253,254,255])*(n*4//8)+bytes([0])*(n*4%8)
    vis=array('q',(min(n,max(0,n-rows//2+r//2))for r in range(rows)))
    if rows>2:vis[0]=0;vis[1]=min(17,n)
    return q,codes,scales,w,vis.tobytes()


def floats_bf16(data):return [struct.unpack('<f',struct.pack('<I',x<<16))[0]for x in array('H',data)]
def key_score(x):
    hi=(x>>32)&0xFFFFFFFF
    bits=hi^0x7FFFFFFF if hi&0x80000000 else hi
    return struct.unpack('<f',struct.pack('<I',bits))[0]
def check_output(raw,tm,rows,n,flags,vis):
    if flags&1:
        data=array('q');data.frombytes(raw)
        for r in range(rows):
            for t in range(n):
                x=data[r*n+t]
                assert (x&0xFFFFFFFF)==0xFFFFFFFF-t,'index/tie bits'
                if t>=vis[r]:assert key_score(x)==-math.inf,'causal mask'
        if flags&2:
            maxima=array('q');maxima.frombytes(tm);nt=(n+63)//64
            for r in range(rows):
                for k in range(nt):assert maxima[r*nt+k]==max(data[r*n+k*64:r*n+min(n,(k+1)*64)]),'tile maximum'
    else:
        data=array('f');data.frombytes(raw)
        for r in range(rows):
            for t in range(n):
                if t>=vis[r]:assert data[r*n+t]==-math.inf,'causal mask'


def cpu_bound(raw,inputs,rows,n,flags):
    q,codes,scales,w,visible=inputs
    q=floats_bf16(q);w=floats_bf16(w);vis=array('q');vis.frombytes(visible)
    vals=(0.,.5,1.,1.5,2.,3.,4.,6.)
    deq=[]
    for t in range(n):
        row=[]
        for k in range(128):
            c=codes[t*64+(k%64)]>>(4 if k>=64 else 0)&15
            row.append((-1 if c&8 else 1)*vals[c&7]*2.**(scales[t*4+k//32]-127))
        deq.append(row)
    data=array('q' if flags&1 else 'f');data.frombytes(raw)
    worst=0.;checked=0
    for r in range(rows):
        for t in range(min(n,vis[r])):
            s=0.;bounds=0.;magnitudes=0.
            for h in range(32):
                terms=[q[(r*32+h)*128+k]*deq[t][k]for k in range(128)]
                dot=math.fsum(terms);wt=w[r*32+h]
                s+=max(dot,0.)*wt
                bounds+=math.fsum(abs(x)for x in terms)*abs(wt)*128*2.**-23
                magnitudes+=abs(max(dot,0.)*wt)
            allow=bounds+magnitudes*40*2.**-23+1e-30
            got=key_score(data[r*n+t])if flags&1 else data[r*n+t]
            assert math.isfinite(got)and abs(got-s)<=allow,(r,t,got,s,allow)
            worst=max(worst,abs(got-s)/allow);checked+=1
    return {'elements':checked,'max_error_over_fp32_bound':worst}


def require_idle_gpu(device=Path('/sys/class/drm/card0/device'), proc=Path('/proc')):
    """The advisory lock alone is insufficient when a running engine has lost its helper."""
    available = int(next(line.split()[1] for line in (proc/'meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    gtt = int((device/'mem_info_gtt_used').read_text())
    if available < 8 * 2**30 or gtt >= 2 * 2**30:
        raise RuntimeError('GPU microbenchmark refused: model/device memory is resident or available memory is below 8 GiB')
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            executable = (entry/'exe').readlink().name
        except OSError:
            continue
        if executable in ('tf-dsv41-lanes', 'tensorfold-native'):
            raise RuntimeError('GPU microbenchmark refused: an inference engine is still running')
    return dict(available_bytes=available, gtt_bytes=gtt)


def main():
    p=argparse.ArgumentParser();p.add_argument('--variants',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--reps',type=int,default=5)
    p.add_argument('--targets',default='120,240,480,960')
    p.add_argument('--correctness-only',action='store_true',help='Run only small parity/mask/bounds cases, without production-size buffers or event timings')
    args=p.parse_args()
    if not 1<=args.reps<=15:raise ValueError('reps outside bounded range')
    targets=[int(x)for x in args.targets.split(',')];assert all(1<=x<=3840 for x in targets)
    specs=json.loads(args.variants.read_text());assert specs[0]['label']=='reference'
    for s in specs:
        assert s['threads']==s['rows_per_group']*32 and s['threads'] in (128,256,512)
        assert Path(s['object']).is_file()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    # Nonblocking: never wait behind or share a GPU with the production model.
    with open('/var/tmp/halo-gpu.lock','a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        idle = require_idle_gpu()
        h=Hip();records=[]
        with args.output.open('x')as out:
            def emit(r):out.write(json.dumps(r)+'\n');out.flush();print(json.dumps(r),flush=True);records.append(r)
            try:
                variants=[h.load(s)for s in specs]
                emit({'kind':'identity','idle_gpu_preflight':idle,'pid':os.getpid(),'variants':[{k:v for k,v in x.items()if k!='fn'}for x in variants]})
                cases=[(1,17,0,False,False),(9,73,3,False,False),(17,65,1,False,False),
                       (33,257,3,False,False),(5,130,0,True,False),(19,193,3,True,False),
                       (5,130,0,False,True),(17,65,1,False,True),(9,73,3,False,True)]
                for rows,n,flags,edges,query_qd in cases:
                    inputs=make_inputs(rows,n,edges=edges,query_qd=query_qd)
                    bufs=[h.buffer(len(b),b)for b in inputs];output=h.buffer(rows*n*(8 if flags&1 else 4));maxima=h.buffer(rows*((n+63)//64)*8)
                    a=Args(*[b[1]for b in bufs],output[1],maxima[1],rows,n,(n+63)//64,flags)
                    vis=array('q');vis.frombytes(inputs[-1]);reference=None
                    for v in variants:
                        for split in (1,7,max(1,min(a.nt,240//((rows+v['rows_per_group']-1)//v['rows_per_group'])))):
                            h.call('hipMemset',output[1],0x5A,output[2]);h.call('hipMemset',maxima[1],0x5A,maxima[2])
                            h.launch(v,a,split);h.call('hipDeviceSynchronize')
                            raw=h.download(output);tm=h.download(maxima);check_output(raw,tm,rows,n,flags,vis)
                            pair=(raw,tm if flags&3==3 else b'')
                            if reference is None:reference=pair
                            assert pair==reference,(v['label'],rows,n,split,'bitwise mismatch')
                            for b in bufs+[output,maxima]:h.guards(b)
                    # Launch selected rows alone with views into the same buffers.
                    item=8 if flags&1 else 4
                    for v in variants:
                        for row in sorted({0,rows//2,rows-1}):
                            one=Args.from_buffer_copy(a)
                            one.q+=row*32*128*2;one.w+=row*32*2;one.vis+=row*8
                            one.out+=row*n*item;one.tmax+=row*a.nt*8;one.rows=1
                            h.launch(v,one,max(1,min(a.nt,240)));h.call('hipDeviceSynchronize')
                            got=h.download(output)
                            assert got[row*n*item:(row+1)*n*item]==reference[0][row*n*item:(row+1)*n*item],'row invariance'
                            if flags&3==3:
                                tm=h.download(maxima)
                                assert tm[row*a.nt*8:(row+1)*a.nt*8]==reference[1][row*a.nt*8:(row+1)*a.nt*8],'row tile maxima'
                    # The new TP2 path uses contiguous half-row views. Check the exact query/weight/visibility
                    # offsets, uneven tails and tile maxima against one full-row launch before any timing claim.
                    for v in variants:
                        h.call('hipMemset',output[1],0x5A,output[2])
                        h.call('hipMemset',maxima[1],0x5A,maxima[2])
                        half=(rows+1)//2
                        for first,last in ((0,half),(half,rows)):
                            if first==last:continue
                            part=Args.from_buffer_copy(a)
                            part.q+=first*32*128*2;part.w+=first*32*2;part.vis+=first*8
                            part.out+=first*n*item;part.tmax+=first*a.nt*8;part.rows=last-first
                            groups=(part.rows+v['rows_per_group']-1)//v['rows_per_group']
                            h.launch(v,part,max(1,min(a.nt,240//groups)))
                        h.call('hipDeviceSynchronize')
                        assert h.download(output)==reference[0],'TP2 half-row scores/keys differ'
                        if flags&3==3:assert h.download(maxima)==reference[1],'TP2 half-row tile maxima differ'
                        for b in bufs+[output,maxima]:h.guards(b)
                    bound=cpu_bound(reference[0],inputs,rows,n,flags)if not edges else None
                    emit({'kind':'correctness','rows':rows,'n':n,'flags':flags,'edge_scales':edges,
                          'query_format':'fp4_qd_bf16'if query_qd else'bf16',
                          'tp2_partition_exact':True,'exact':True,'cpu_bound':bound})
                    h.release_buffers()
                if args.correctness_only:
                    emit({'kind':'complete','passed':True,'correctness_only':True})
                    return
                # Full production-sized compressed prefixes with bounded score workspace.
                for rows,n in [(512,8192),(256,32768),(128,131072),(64,262144),(32,524224)]:
                    inputs=make_inputs(rows,n);bufs=[h.buffer(len(b),b)for b in inputs]
                    output=h.buffer(rows*n*8);maxima=h.buffer(rows*((n+63)//64)*8)
                    a=Args(*[b[1]for b in bufs],output[1],maxima[1],rows,n,(n+63)//64,3)
                    reference=None
                    entries=[]
                    for v in variants:
                        for target in targets:
                            groups=(rows+v['rows_per_group']-1)//v['rows_per_group'];split=max(1,min(a.nt,target//groups))
                            entries.append((v,target,split))
                    # Fixed seeded interleaving of complete variant/target trials reduces heat/order bias.
                    random.Random(rows+n).shuffle(entries)
                    for v,target,split in entries:
                        h.launch(v,a,split);h.call('hipDeviceSynchronize')
                        raw=h.download(output);tm=h.download(maxima)
                        digest=hashlib.sha256(raw+tm).hexdigest()
                        if reference is None:reference=digest
                        assert digest==reference,(v['label'],rows,n,target,'bitwise mismatch')
                        for b in bufs+[output,maxima]:h.guards(b)
                        start,end=h.event(),h.event();times=[]
                        for _ in range(args.reps):
                            h.call('hipEventRecord',start,None)
                            for _ in range(3):h.launch(v,a,split)
                            h.call('hipEventRecord',end,None);h.call('hipEventSynchronize',end)
                            ms=C.c_float();h.call('hipEventElapsedTime',C.byref(ms),start,end);times.append(ms.value/3)
                        emit({'kind':'timing','label':v['label'],'rows':rows,'n':n,'target':target,'splits':split,
                              'resident_blocks':v['resident_blocks'],'samples_ms':times,'median_ms':statistics.median(times),
                              'min_ms':min(times),'max_ms':max(times),'output_sha256':digest})
                    h.release_buffers()
                emit({'kind':'complete','passed':True})
            finally:h.close()
if __name__=='__main__':main()
