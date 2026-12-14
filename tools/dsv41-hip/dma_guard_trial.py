#!/usr/bin/env python3
"""Short shared TTFT, decode service gaps and eight uncached streams in captured recovery windows."""
import argparse
import datetime
import json
import math
import shlex
import statistics
import sys
from dma_gain_trial import assignments, effective
from dma_research import SOURCE, identity, private_config
from research_window import Window, W


def p95(values):
    return sorted(values)[math.ceil(.95*len(values))-1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--label', required=True)
    p.add_argument('--a-bundle', default='rdma-overlap-cadence')
    p.add_argument('--b-bundle', default='rdma-overlap-cadence')
    p.add_argument('--a-env', action='append', default=[])
    p.add_argument('--b-env', action='append', default=[])
    p.add_argument('--order', choices=('AB','BA'), default='AB')
    p.add_argument('--cases', type=int, choices=(8,16,32), default=8)
    p.add_argument('--vision', action='store_true')
    a=p.parse_args()
    if any(not __import__('re').fullmatch('[A-Za-z0-9_-]+',v) for v in (a.label,a.a_bundle,a.b_bundle)):
        raise ValueError('Literal bundle names required')
    settings={'A':assignments(a.a_env),'B':assignments(a.b_env)}
    commit=identity()
    rid='dma-guards-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+a.label+'-'+a.order
    outputs={}
    with Window(rid) as window:
        recovery=json.loads(window.path.read_text())['recovery_config']
        window.sample(rid)
        for mode in a.order:
            bundle=a.a_bundle if mode=='A' else a.b_bundle
            run=rid+'-'+mode
            text=private_config(recovery,bundle,run,[])
            flags=' '.join(k+'='+v for k,v in settings[mode].items())
            if flags:
                for rank in (0,1):text+=f'WRAP{rank}="${{WRAP{rank}}} /usr/bin/env {flags}"\n'
            config=W/'config'/(run+'.conf')
            config.write_text(text);config.chmod(0o600)
            window.run(['scp','-q',str(config),'node0:tfp/prefill-optimization/config/'],'config-'+mode,15)
            window.start(config,run)
            verified=effective(run,{'TF_COLL_BULK':'rdma_dmabuf',**settings[mode]})
            short=W/'results'/(run+'-short.jsonl')
            window.run([sys.executable,str(SOURCE/'tools/dsv41-hip/shared_ttft.py'),'--label',run,
                '--url','http://192.168.100.79:8181','--output',str(short),'--cases',str(a.cases)],
                'shared-short-'+mode,240,minimum=280)
            tests={}
            for script in ('mixed_check.py','multi_prefill_check.py'):
                out=W/'results'/(run+'-'+script.removesuffix('.py')+'.json')
                window.run([sys.executable,str(W/'scripts'/script),'--output',str(out)],script+'-'+mode,180,minimum=210)
                value=json.loads(out.read_text())
                if not value['passed']:raise RuntimeError('Guard failed: '+script)
                tests[script]=value
            if a.vision and mode=='B':
                out=W/'results'/(run+'-vision.json')
                window.run([sys.executable,str(W/'scripts/vision_check.py'),'--output',str(out),'--boundary'],
                    'vision-'+mode,150,minimum=180)
                tests['vision']=json.loads(out.read_text())
            window.stop(config,run)
            window.run(['scp','-q',f'node0:tfp/prefill-optimization/runs/{run}/rank0.log',
                str(W/'profiles'/(run+'-rank0.log'))],'rank0-'+mode,15)
            (W/'profiles'/(run+'-rank1.log')).write_bytes((W/'runs'/run/'rank1.log').read_bytes())
            outputs[mode]=dict(effective=verified,short=[json.loads(line) for line in short.read_text().splitlines()],tests=tests)
        report=dict(run=rid,controller_commit=commit,order=a.order,settings=settings,cases=a.cases,short=[])
        for size in (512,4096):
            cells={mode:[r for r in outputs[mode]['short'] if r['prompt_tokens']==size] for mode in ('A','B')}
            if any(len(c)!=a.cases for c in cells.values()):raise RuntimeError('Missing short requests')
            if any(x['fixture_sha256']!=y['fixture_sha256'] or x['token_ids_sha256']!=y['token_ids_sha256'] for x,y in zip(cells['A'],cells['B'])):
                raise RuntimeError('Exact short request outputs changed')
            values={mode:dict(median=statistics.median(r['ttft_seconds'] for r in cell),
                p95=p95([r['ttft_seconds'] for r in cell])) for mode,cell in cells.items()}
            report['short'].append(dict(tokens=size,modes=values,p95_ratio=values['B']['p95']/values['A']['p95'],exact=True))
        mixed={mode:outputs[mode]['tests']['mixed_check.py'] for mode in ('A','B')}
        report['solo_decode_ratio']=mixed['B']['solo_decode']['decode_tokens_per_s_from_first_to_last_event']/mixed['A']['solo_decode']['decode_tokens_per_s_from_first_to_last_event']
        report['mixed_max_gap_ratio']=mixed['B']['mixed_decode']['max_event_gap_s']/mixed['A']['mixed_decode']['max_event_gap_s']
        report['eight_streams_exact']=all(outputs[mode]['tests']['multi_prefill_check.py']['passed'] for mode in ('A','B'))
        report['screen_passed']=all(row['p95_ratio']<=1.02 for row in report['short']) and report['solo_decode_ratio']>=.98 and report['mixed_max_gap_ratio']<=1.05
        report['limits']='One ordered guard screen; repeat/reverse for a retained candidate. Unpurged filesystem caches; all engine prompt caches disabled. Mixed gaps are observed SSE event gaps.'
        (W/'results'/(rid+'-summary.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
