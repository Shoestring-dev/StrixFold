#!/usr/bin/env python3
"""Same-process AB/BA first-token trials with private per-admission controls."""
import argparse
import datetime
import json
import math
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
from dma_research import SOURCE, identity, private_config
from research_window import Window, W


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bundle', default='dma-first-token-v3')
    p.add_argument('--sizes', default='512')
    p.add_argument('--qual', action='store_true')
    p.add_argument('--qual-reference', type=Path)
    p.add_argument('--bank-scan', type=Path)
    a = p.parse_args()
    if not a.qual and not a.qual_reference:
        raise ValueError('Run qualification or supply its passing receipt')
    if a.qual_reference:
        if json.loads(a.qual_reference.read_text())['summary']['fail']:
            raise ValueError('Qualification did not pass')
    commit = identity()
    rid = 'dma-balanced-' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    relative = 'tfp/prefill-optimization/config/'+rid+'.flag'
    remote_inputs = 'tfp/prefill-optimization/benchmarks/'+rid
    # Provision and validate the client workspace before taking the serving model offline.
    subprocess.run(['ssh', '-o', 'BatchMode=yes', 'node0', 'mkdir', '-p', remote_inputs,
                    'tfp/prefill-optimization/results'], check=True, timeout=20)
    subprocess.run(['scp', '-qr', str(W/'benchmarks/realtext-v1/short'), 'node0:'+remote_inputs+'/'], check=True, timeout=30)
    check = ('import json;from pathlib import Path;p=Path.home()/'+repr(remote_inputs)+'/"short";'
             'assert all(len(json.loads((p/str(n)/(str(i).zfill(2)+".json")).read_text()))==n for n in(512,4096) for i in range(32));'
             'assert (Path.home()/"tfp/prefill-optimization/results").is_dir()')
    subprocess.run(['ssh', '-o', 'BatchMode=yes', 'node0', 'python3 -c '+shlex.quote(check)], check=True, timeout=20)
    outputs = []
    with Window(rid) as window:
        if a.bank_scan:
            window.run([sys.executable, str(SOURCE/'tools/dsv41-hip/bank_layout_scan.py'), '--output', str(a.bank_scan)],
                       'bank-layout-scan', 110, minimum=500)
        baseline = json.loads(window.path.read_text())['recovery_config']
        # The flag has no production reader. Never replace its inode while the engine is using it.
        flag = Path.home()/relative
        flag.write_bytes(b'0')
        flag.chmod(0o600)
        window.run(['scp', '-q', str(flag), 'node0:'+relative], 'control-copy', 15)
        extra = ['TF_DS_DEFER_INITIAL_DRAFT=1', 'TF_DS_DEFER_INITIAL_DRAFT_FILE=$HOME/'+relative]
        config = W/'config'/(rid+'.conf')
        config.write_text(private_config(baseline, a.bundle, rid, extra))
        config.chmod(0o600)
        window.run(['scp', '-q', str(config), 'node0:tfp/prefill-optimization/config/'], 'config-copy', 15)
        window.sample(rid)
        window.start(config, rid)
        if a.qual:
            set_mode = ('import os;from pathlib import Path;p=Path.home()/'+repr(relative)+';'
                        'f=os.open(p,os.O_RDWR);assert os.pwrite(f,b"1",0)==1;os.close(f)')
            window.run(['ssh', 'node0', 'python3 -c '+shlex.quote(set_mode)], 'mode-on', 15)
            cases = 'health,probe,repeat,stream_equal,short,system_multi,tools,json,thinking,stop,max_tokens,seeded,concurrent,cancel,drafts,drafts_budget,drafts_eos,drafts_cancel,drafts_accounting'
            qual = W/'results'/(rid+'-qual.json')
            window.run([sys.executable, str(SOURCE/'tools/dsv41-hip/qual/serve_qual.py'), 'http://192.168.100.79:8181',
                        str(qual), '--model', 'DeepSeek V4.1 Flash', '--context', '1046510', '--drafts', '1', '--long', '1',
                        '--cases', cases], 'qual', 200, minimum=450)
        out = W/'results'/(rid+'.jsonl')
        # Run the standard-library client on Vivian so its one-byte control is local and modes alternate without reload.
        remote_script = 'tfp/prefill-optimization/deploy/'+a.bundle+'/tools/dsv41-hip/shared_ttft.py'
        remote_output = 'tfp/prefill-optimization/results/'+out.name
        cmd = ['ssh', 'node0', 'python3', remote_script, '--url', 'http://127.0.0.1:8181', '--label', rid,
               '--sizes', a.sizes, '--fixtures', '/home/vivian/'+remote_inputs+'/short', '--control-file', '/home/vivian/'+relative,
               '--output', '/home/vivian/'+remote_output]
        window.run(cmd, 'paired-requests', 660, minimum=300)
        window.run(['scp', '-q', 'node0:'+remote_output, str(out)], 'result-copy', 20)
        window.run(['scp', '-q', 'node0:'+remote_output.removesuffix('.jsonl')+'.background.json',
                    str(out.with_suffix('.background.json'))], 'background-copy', 20)
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        for size in [int(x) for x in a.sizes.split(',')]:
            cell = [r for r in rows if r['prompt_tokens'] == size]
            modes = {mode:[r for r in cell if r['defer_initial_draft']==mode] for mode in (0,1)}
            if any(len(v)!=32 for v in modes.values()):
                raise RuntimeError('Incomplete balanced series')
            if any(x['token_ids']!=y['token_ids'] or x['fixture_sha256']!=y['fixture_sha256'] for x,y in zip(modes[0],modes[1])):
                raise RuntimeError('Paired token equality failed')
            stats = {mode:dict(median=statistics.median(r['ttft_seconds']for r in rs),
                              p95=sorted(r['ttft_seconds']for r in rs)[math.ceil(.95*len(rs))-1],
                              min=min(r['ttft_seconds']for r in rs), max=max(r['ttft_seconds']for r in rs)) for mode,rs in modes.items()}
            outputs.append(dict(tokens=size, modes=stats, exact_tokens_equal=True,
                                p95_reduction_percent=100*(1-stats[1]['p95']/stats[0]['p95']),
                                median_reduction_percent=100*(1-stats[1]['median']/stats[0]['median'])))
        window.stop(config, rid)
        window.run(['scp', '-q', f'node0:tfp/prefill-optimization/runs/{rid}/rank0.log', str(W/'profiles'/(rid+'-rank0.log'))], 'rank0-log', 20)
        (W/'profiles'/(rid+'-rank1.log')).write_bytes((W/'runs'/rid/'rank1.log').read_bytes())
        report = dict(run=rid, controller_commit=commit, bundle=a.bundle, results=outputs,
                      client='Vivian loopback, raw exact token IDs', design='32 distinct input pairs per size, balanced AB/BA, same native process and background decoder',
                      limits='Screen only. Private control introduces the same small per-admission read for both modes. Prefill timer shifts initial head work into decode; no GPU prompt throughput claim.')
        (W/'results'/(rid+'-summary.json')).write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
