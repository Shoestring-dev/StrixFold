#!/usr/bin/env python3
"""Correctness-first screening of shared-lane first-token scheduling versus active DMA-on."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from dma_research import SOURCE, identity, private_config
from research_window import Window, W


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bundle', default='dma-first-token-v2')
    p.add_argument('--cases', type=int, default=32)
    p.add_argument('--mode', choices=('both', 'baseline', 'on'), default='both')
    a = p.parse_args()
    if not 1 <= a.cases <= 32:
        raise ValueError('Use at most 32 frozen short cases')
    commit = identity()
    rid = 'dma-ttft-' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    outputs = {}
    with Window(rid) as window:
        recovery = json.loads(window.path.read_text())['recovery_config']
        window.sample(rid)
        for mode, bundle, extra in [('on', a.bundle, ['TF_DS_DEFER_INITIAL_DRAFT=1']),
                                     ('baseline', 'rdma-overlap-cadence', [])]:
            if a.mode != 'both' and a.mode != mode:
                continue
            run = rid+'-'+mode
            config = W/'config'/(run+'.conf')
            config.write_text(private_config(recovery, bundle, run, extra))
            config.chmod(0o600)
            window.run(['scp', '-q', str(config), 'node0:tfp/prefill-optimization/config/'], 'copy-'+mode, 30)
            window.start(config, run)
            if mode == 'on':
                cases = 'health,probe,repeat,stream_equal,short,system_multi,tools,json,thinking,stop,max_tokens,seeded,concurrent,cancel,drafts,drafts_budget,drafts_eos,drafts_cancel,drafts_accounting'
                window.run([sys.executable, str(SOURCE/'tools/dsv41-hip/qual/serve_qual.py'),
                            'http://192.168.100.79:8181', str(W/'results'/(run+'-qual.json')), '--model',
                            'DeepSeek V4.1 Flash', '--context', '1046510', '--drafts', '1', '--long', '1', '--cases', cases],
                           'qual-'+mode, 200, minimum=550)
            out = W/'results'/(run+'-shared.jsonl')
            window.run([sys.executable, str(SOURCE/'tools/dsv41-hip/shared_ttft.py'), '--label', mode,
                        '--cases', str(a.cases), '--output', str(out)], 'shared-'+mode, 300, minimum=320)
            numeric = W/'results'/(run+'-code32.jsonl')
            window.run([sys.executable, str(W/'scripts/prefill_bench.py'), '--url', 'http://192.168.100.79:8181',
                        '--inputs', str(W/'benchmarks/realtext-v1/code/20261205'), '--sizes', '32768', '--reps', '1',
                        '--max-tokens', '64', '--label', mode, '--output', str(numeric)], 'code32-'+mode, 60, minimum=75)
            outputs[mode] = dict(shared=str(out), code32=str(numeric),
                                 config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                                 source_commit=json.loads((W/'deploy'/bundle/'DEPLOY.json').read_text())['commit'])
            window.stop(config, run)
            window.run(['scp', '-q', f'node0:tfp/prefill-optimization/runs/{run}/rank0.log',
                        str(W/'profiles'/(run+'-rank0.log'))], 'log-'+mode, 30)
            (W/'profiles'/(run+'-rank1.log')).write_bytes((W/'runs'/run/'rank1.log').read_bytes())
        rows = {mode: [json.loads(line) for line in Path(value['shared']).read_text().splitlines()]
                for mode, value in outputs.items()}
        if a.mode != 'both':
            (W/'results'/(rid+'-partial.json')).write_text(json.dumps(dict(controller_commit=commit,
                outputs=outputs, paired=False, note='One-mode data only; no improvement claim'), indent=2))
            print(json.dumps(dict(run=rid, mode=a.mode, completed=True)), flush=True)
            return
        if len(rows['on']) != len(rows['baseline']):
            raise RuntimeError('Incomplete paired short series')
        checks = [(x['fixture_sha256'] == y['fixture_sha256'] and x['token_ids'] == y['token_ids'])
                  for x, y in zip(rows['on'], rows['baseline'])]
        code = [json.loads(Path(value['code32']).read_text()) for value in outputs.values()]
        correct = all(checks) and code[0]['token_ids_sha256'] == code[1]['token_ids_sha256']
        report = dict(schema='strixfold-initial-draft-screen/1', controller_commit=commit, outputs=outputs,
                      shared_output_checks=checks, code32_tokens_equal=code[0]['token_ids_sha256'] == code[1]['token_ids_sha256'],
                      passed=correct, limits='Fixed order candidate then baseline; screen only. A gain requires balanced repetitions and full stability gates. Shared prefill timer moves the initial draft into decode; do not call that change a GPU prefill improvement.')
        (W/'results'/(rid+'-screen.json')).write_text(json.dumps(report, indent=2))
        if not correct:
            raise RuntimeError('First-token scheduling changed output tokens')
    print(json.dumps(dict(run=rid, passed=True, restored=True)), flush=True)


if __name__ == '__main__':
    main()
