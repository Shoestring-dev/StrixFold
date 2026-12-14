#!/usr/bin/env python3
"""First model-level exact-row qualification, with owner rereads; not a performance-retention benchmark."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

W = Path.home()/'tfp/prefill-optimization'
SOURCE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SOURCE/'tools/dsv41-hip'))
from dma_research import identity, private_config
from research_window import Window


def set_mode(relative, mode):
    local = Path.home()/relative
    fd = os.open(local, os.O_RDWR)
    try:
        if os.pwrite(fd, str(mode).encode(), 0) != 1:
            raise RuntimeError('Local control write failed')
    finally:
        os.close(fd)
    program = ('import os;from pathlib import Path;p=Path.home()/'+repr(relative)+';'
               'f=os.open(p,os.O_RDWR);assert os.pwrite(f,'+repr(str(mode).encode())+',0)==1;os.close(f)')
    subprocess.run(['ssh', '-o', 'BatchMode=yes', 'node0', 'python3 -c '+shlex.quote(program)],
                   check=True, timeout=15)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bundle', default='dma-engram-helper-v4')
    p.add_argument('--heads', type=int, choices=(2,4,6,8), default=4)
    a = p.parse_args()
    commit = identity()
    for fault in ('none','site','close'):
        paths = list((W/'results').glob('*-'+a.bundle+'-aux-'+fault+'.json'))
        if not paths or not all(json.loads(path.read_text())['passed'] for path in paths):
            raise RuntimeError('Require exact-pattern and fault gates before loading the model')
    rid = 'dma-helper-' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    relative = 'tfp/prefill-optimization/config/'+rid+'.flag'
    flag = Path.home()/relative
    with flag.open('xb') as f:
        f.write(b'0')
    flag.chmod(0o600)
    subprocess.run(['scp','-q',str(flag),'node0:'+relative],check=True,timeout=20)
    fixtures = [(512,W/'benchmarks/realtext-v1/short/512/00.json'),
                (4096,W/'benchmarks/realtext-v1/code/20261205/4096.json'),
                (16384,W/'benchmarks/realtext-v1/code/20261205/16384.json')]
    outputs = []
    with Window(rid) as window:
        baseline = json.loads(window.path.read_text())['recovery_config']
        config = W/'config'/(rid+'.conf')
        extra = ['TF_DS_ENGRAM_HELPER_HEADS='+str(a.heads), 'TF_DS_ENGRAM_HELPER_VERIFY=1',
                 'TF_DS_ENGRAM_HELPER_FILE=$HOME/'+relative, 'TF_DS_PREFILL_IO_STATS=1']
        config.write_text(private_config(baseline,a.bundle,rid,extra))
        config.chmod(0o600)
        window.run(['scp','-q',str(config),'node0:tfp/prefill-optimization/config/'],'config-copy',15)
        window.sample(rid)
        window.start(config,rid)
        for size,fixture in fixtures:
            pair=[]
            for mode in (0,1):
                set_mode(relative,mode)
                out=W/'results'/f'{rid}-{size}-mode{mode}.json'
                program=('import json;from pathlib import Path;from prefill_bench import run;'
                         'ids=json.loads(Path('+repr(str(fixture))+').read_text());'
                         'r=run("http://192.168.100.79:8181",ids,'+repr(rid)+',max_tokens=64);'
                         'assert r["cached_tokens"]==0;'
                         'Path('+repr(str(out))+').write_text(json.dumps(r,indent=2));'
                         'print(json.dumps({k:r[k]for k in("prompt_tokens","engine_prefill_seconds","ttft_seconds","token_ids_sha256")}))')
                env=os.environ.copy();env['PYTHONPATH']=str(W/'scripts')
                window.run([sys.executable,'-c',program],f'qual-{size}-mode{mode}',120,env=env,minimum=150)
                result=json.loads(out.read_text());pair.append(result)
                if result['prompt_tokens']!=size or result['cached_tokens']!=0:
                    raise RuntimeError('Incorrect cold accounting')
            if pair[0]['token_ids_sha256']!=pair[1]['token_ids_sha256']:
                raise RuntimeError('Delegation changed generated token IDs')
            outputs.append(dict(tokens=size,exact_tokens_equal=True,modes=pair))
        window.stop(config,rid)
        window.run(['scp','-q',f'node0:tfp/prefill-optimization/runs/{rid}/rank0.log',str(W/'profiles'/(rid+'-rank0.log'))],'rank0-log',20)
        (W/'profiles'/(rid+'-rank1.log')).write_bytes((W/'runs'/rid/'rank1.log').read_bytes())
        hashes=[]
        for line in(W/'profiles'/(rid+'-rank0.log')).read_text().splitlines():
            if line.startswith('{"prompt_logits"'):
                hashes.append(json.loads(line))
        for size,_ in fixtures:
            relevant=[r['sha256']for r in hashes if r['rows']==size]
            if len(relevant)!=2 or relevant[0]!=relevant[1]:
                raise RuntimeError('Full-vocabulary FP32 logits differ between modes')
        if next(r['sha256']for r in hashes if r['rows']==4096)!='c73e67c2658419d01dc4f7bdfb2b95b150111a3dfb051a738174aecde0e9bc3b':
            raise RuntimeError('4K original DMA-on full-logit golden mismatch')
        report=dict(run=rid,bundle=a.bundle,controller_commit=commit,heads=a.heads,owner_raw_rereads=True,
                    full_logits_equal=True,original_4k_golden_matches=True,outputs=outputs,
                    limits='Correctness qualification with deliberately duplicated owner I/O; timings are not optimized performance results.')
        (W/'results'/(rid+'-qual.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(run=rid,passed=True,restored=True)),flush=True)


if __name__=='__main__':
    main()
