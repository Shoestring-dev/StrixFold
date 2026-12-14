#!/usr/bin/env python3
"""One full uncached long prompt in one independently recovered process/window."""
import argparse,datetime,hashlib,json,os,re,subprocess,sys
from pathlib import Path
from dma_gain_trial import effective
from dma_research import identity
from production_compare import ORIGINAL,CANDIDATE,PROFILES,config_text,settings,verify_artifacts
from research_window import W,Window,validate_extended_window

ROOT=Path(__file__).resolve().parent
SIZES=(120000,250000,500000,1000000)

def approval(path,tokens,minutes):
    return validate_extended_window(path,minutes,tokens)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--tokens',type=int,choices=SIZES,required=True)
    p.add_argument('--mode',choices=PROFILES,required=True);p.add_argument('--block',type=int,choices=(1,2),required=True)
    p.add_argument('--seed',type=int,default=20261205);p.add_argument('--minutes',type=int,default=20);p.add_argument('--approval',type=Path)
    a=p.parse_args();approval(a.approval,a.tokens,a.minutes)
    if a.tokens==1000000 and a.minutes<=20:
        p.error('The one-million-token protocol needs an explicitly approved extended window; no engine was stopped')
    source=identity();artifacts=verify_artifacts();fixture=W/'benchmarks/realtext-long-v1/code'/str(a.seed)/f'{a.tokens}.json'
    corpus=json.loads((fixture.parent/'corpus.json').read_text());raw=fixture.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==corpus['fixtures'][str(a.tokens)]
    assert len(json.loads(raw))==a.tokens
    run='long-production-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+f'-{a.tokens}-b{a.block}-{a.mode}'
    config=W/'config'/(run+'.conf');text=config_text((Path.home()/'tfp/run/conf/production-vision.conf').read_text(),a.mode,run)
    fd=os.open(config,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w')as f:f.write(text)
    kwargs=dict(extended_approval=a.approval,workload_tokens=a.tokens)if a.minutes>20 else{}
    with Window(run,minutes=a.minutes,**kwargs)as window:
        window.sample(run);window.run(['scp','-q',str(config),'node0:tfp/prefill-optimization/config/'],'copy-config',20)
        window.start(config,run);env=effective(run,settings(a.mode))
        out=W/'results'/(run+'-request.json');left=window.remaining()
        # Leave time to stop and collect logs before the reserved recovery phase.
        minimum=a.tokens/(600 if a.minutes>20 else 700)+35
        if left<minimum:raise RuntimeError('Full requested prompt cannot fit remaining work budget; no truncated prompt submitted')
        timeout=left-35
        command=[sys.executable,str(ROOT/'long_production_request.py'),'--fixture',str(fixture),'--output',str(out),
                 '--label',run,'--timeout',str(timeout)]
        window.run(command,'full-request',timeout+5,cwd=ROOT,minimum=minimum)
        row=json.loads(out.read_text());assert row['cached_tokens']==0 and row['prompt_tokens']==a.tokens
        row.update(mode=a.mode,warmup=False,repetition=0,resource_run=run,seed=a.seed,block=a.block,
            source_commit=ORIGINAL if a.mode=='original'else CANDIDATE,controller_commit=source,
            fixture_sha256=hashlib.sha256(raw).hexdigest(),fixture_relative=str(fixture.relative_to(W)),
            config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
            protocol='One full first-after-start prompt; no full-size warmup. Readiness probe42tokens excluded; filesystem caches unpurged.')
        out.write_text(json.dumps(row,indent=2))
        window.stop(config,run)
        log=W/'profiles'/(run+'-rank0.log');window.run(['scp','-q',f'node0:tfp/prefill-optimization/runs/{run}/rank0.log',str(log)],'copy-log',20)
        (W/'profiles'/(run+'-rank1.log')).write_bytes((W/'runs'/run/'rank1.log').read_bytes())
        logits=[json.loads(l)for l in log.read_text().splitlines()if l.startswith('{"prompt_logits"')and json.loads(l)['rows']==a.tokens]
        assert len(logits)==1,'Expected the full prompt final-position FP32 vocabulary record'
        ids=row['extras']['tensorfold']['token_ids'];assert ids and hashlib.sha256(json.dumps(ids).encode()).hexdigest()==row['token_ids_sha256']
        if a.mode=='dma_on':assert re.search(r'bulk_rdma_tiles prepared_gathers=[1-9][0-9]*',log.read_text())
        result=dict(run=run,tokens=a.tokens,mode=a.mode,block=a.block,seed=a.seed,source_commit=row['source_commit'],controller_commit=source,
            original_reference=ORIGINAL,latest_native=CANDIDATE,artifacts=artifacts,effective=env,
            request_file=out.name,vocabulary=logits[0],token_ids_sha256=row['token_ids_sha256'],input_sha256=row['input_sha256'],
            engine_prefill_tps=row['engine_prefill_tps'],ttft_seconds=row['ttft_seconds'],minutes=a.minutes,
            limits=row['protocol']+' Compare exact output across all profiles after the logical block completes; one process sample is not a qualified speed gain.')
    # Only advertise completion after verified recovery, never while the service is still restoring.
    with(W/'results'/(run+'-summary.json')).open('x')as f:json.dump(result,f,indent=2)
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
