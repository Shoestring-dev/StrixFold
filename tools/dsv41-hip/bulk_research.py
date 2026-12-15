#!/usr/bin/env python3
"""Guarded, reproducible bulk-RDMA memory gates and private engine comparisons."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from research_window import Window, W


def wait_pair(processes, seconds, expected_failure=False):
    deadline = time.monotonic() + seconds
    while True:
        codes = [proc.poll() for proc in processes]
        if not expected_failure and any(code is not None and code != 0 for code in codes):
            raise RuntimeError(f'Rank process failure: {codes} (75=GPU lock busy,124=deadline)')
        if all(code is not None for code in codes):
            return codes
        if time.monotonic() >= deadline:
            raise TimeoutError('Rank pair deadline')
        time.sleep(.05)


def pair_probe(binary, prefix):
    processes = []
    files = []
    try:
        for rank in (0, 1):
            out = prefix.with_name(prefix.name + f'-rank{rank}.jsonl').open('x')
            err = prefix.with_name(prefix.name + f'-rank{rank}.stderr').open('x')
            files += [out, err]
            device = 'rocep197s0' if rank == 0 else 'rocep195s0'
            # Independent remote timeout also bounds cleanup if SSH/controller disappears.
            script = ('source "$HOME/tfp/env.sh"; exec timeout --kill-after=10 240 '
                      'flock -w 30 /var/tmp/halo-gpu.lock '
                      f'"$HOME/tfp/prefill-optimization/scripts/{binary.name}" {rank} {device} 29840')
            args = ['ssh', '-o', 'BatchMode=yes', 'node0', 'bash', '-s'] if rank == 0 else ['bash', '-s']
            proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=out, stderr=err)
            proc.stdin.write(script.encode())
            proc.stdin.close()
            processes.append(proc)
        wait_pair(processes, 255)
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=15)
        for file in files:
            file.close()
    for rank in (0, 1):
        rows = [json.loads(line) for line in prefix.with_name(prefix.name + f'-rank{rank}.jsonl').read_text().splitlines()]
        assert rows[-1] == dict(kind='complete', rank=rank, cases=56, gpu_errors=0), rows[-1]
        assert len(rows) == 57 and all(r['gpu_errors'] == 0 for r in rows)


def pair_collective(args):
    files, processes = [], []
    try:
        for rank in (0, 1):
            output = args.prefix.with_name(args.prefix.name + f'-rank{rank}.log').open('x')
            output.write(json.dumps(dict(kind='launch', rank=rank, mode=args.modes, chunk_mib=args.chunk_mib,
                                         window=args.window, bulk_progress=args.bulk_progress, inflight=args.inflight, signal_every=args.signal_every, schedule=args.schedule, producer_poll_us=args.producer_poll_us, bundle=args.bundle)) + '\n')
            output.flush()
            files.append(output)
            device = 'rocep197s0' if rank == 0 else 'rocep195s0'
            root = f'"$HOME/tfp/prefill-optimization/deploy/{args.bundle}/native-hip'
            program = root + '/test/tf-dsv41-coll-check"'
            if args.binary:
                if not re.fullmatch(r'[A-Za-z0-9_-]+', args.binary.name):
                    raise ValueError('Literal isolated binary name only')
                program = f'"$HOME/tfp/prefill-optimization/scripts/{args.binary.name}"'
            script = ('set -e; source "$HOME/tfp/env.sh"; ' + program + ' --capabilities; exec timeout --kill-after=10 120 '
                      'flock -E 75 -w 30 /var/tmp/halo-gpu.lock /usr/bin/time -f '
                      "'{\"kind\":\"process_resources\",\"user_s\":%U,\"system_s\":%S,\"wall_s\":%e,\"max_rss_kib\":%M}' "
                      'env TF_COLL_KIND=rdma '
                      f'TF_RDMA_DEVICES={device} TF_RDMA_GID_INDEX=3 TF_COLL_SLOT_KIB=4352 '
                      'TF_COLL_STAGING=dma TF_COLL_PROGRESS_MS=10000 TF_COLL_GPU_WAIT_S=30 TF_COLL_STATS=1 '
                      f'TF_COLL_BULK={args.modes} TF_COLL_BULK_PROGRESS={args.bulk_progress} TF_COLL_BULK_INFLIGHT={args.inflight} TF_COLL_BULK_SIGNAL_EVERY={args.signal_every} TF_COLL_BULK_SCHED={args.schedule} TF_COLL_BULK_PRODUCER_POLL_US={args.producer_poll_us} TF_COLL_BULK_PRODUCER_TILES={args.producer_tiles} TF_COLL_BULK_PRODUCER_FENCE={args.producer_fence} TF_COLL_BULK_EARLY_RX={int(args.early_rx)} TF_COLL_BULK_CHUNK_MIB={args.chunk_mib} TF_COLL_BULK_WINDOW={args.window} '
                      f'{program} {rank} 10.44.0.1 29840 '
                      f'--kit {root}/share/tensorfold/hip/gfx1151/dsv41" --bulk-reps {args.reps} --warmups {args.warmups} --inplace {int(args.inplace)}')
            if args.inflight == 2:
                script += ' --ticket-check 1'
            if args.tile_fault:
                script=script.replace('TF_COLL_PROGRESS_MS=10000 TF_COLL_GPU_WAIT_S=30','TF_COLL_PROGRESS_MS=5000 TF_COLL_GPU_WAIT_S=1')
                if not re.fullmatch(r'[A-Za-z0-9_-]+',args.prefix.name):raise ValueError('Literal trace basename required')
                script=script.replace('env TF_COLL_KIND=rdma ',f'env TF_DS_PREFILL_TRACE=1 TF_DS_PREFILL_TRACE_FILE="$HOME/tfp/prefill-optimization/results/{args.prefix.name}-rank{rank}.tfpt" TF_COLL_KIND=rdma ',1)
                script+=' --tile-fault '+args.tile_fault
            if args.fault:
                # Only our unloaded-model harness receives faults; production PIDs are never signaled.
                script = script.replace('TF_COLL_PROGRESS_MS=10000 TF_COLL_GPU_WAIT_S=30',
                                        'TF_COLL_PROGRESS_MS=500 TF_COLL_GPU_WAIT_S=1')
                if args.fault == 'ticket_site':script += ' --ticket-fault 1'
                else:script += f' --fault-calls prefill --at 1 --fault {args.fault}' if rank == 0 else ' --fault-calls prefill --peer-faults 1'
            command = ['ssh', '-o', 'BatchMode=yes', 'node0', 'bash', '-s'] if rank == 0 else ['bash', '-s']
            proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT)
            proc.stdin.write(script.encode())
            proc.stdin.close()
            processes.append(proc)
        codes = wait_pair(processes, 135, expected_failure=bool(args.fault or args.tile_fault))
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=15)
        for file in files:
            file.close()
    if args.tile_fault and args.tile_fault!='kill':
        import struct
        remote='node0:tfp/prefill-optimization/results/'+args.prefix.name+'-rank0.tfpt'
        local=args.prefix.with_name(args.prefix.name+'-rank0.tfpt')
        subprocess.run(['scp','-q',remote,str(local)],check=True,timeout=15)
        raw=local.read_bytes()
        assert raw[:8]==b'TFPT0001'and(len(raw)-8)%48==0,'Incomplete partial fault trace'
        events=[struct.unpack_from('<QQQQIIII',raw,i)for i in range(8,len(raw),48)]
        ready=[r for r in events if r[-1]==25] # bulk_tile_ready, appended without renumbering existing kinds
        writes=[r for r in events if r[-1]==20] # bulk_write_posted
        assert len(ready)==1 and ready[0][2]==5<<20,'Expected exactly the first GPU producer prefix'
        assert len(writes)==1 and writes[0][2]==4<<20 and writes[0][5]==0,'NIC crossed an unfinished producer prefix'
    for rank in (0, 1):
        text = args.prefix.with_name(args.prefix.name + f'-rank{rank}.log').read_text()
        if args.tile_fault:
            wanted=0 if rank==0 and args.tile_fault=='close'else 137 if rank==0 and args.tile_fault=='kill'else 3
            assert codes[rank]==wanted,(rank,codes)
            assert '"bulk_partial_failures":true'in text,'Native bundle lacks partial producer failure gates'
            if wanted==3:assert re.search(r'tile-fault-result: rank=\d+ kind='+args.tile_fault+r' error=\w+ persistent=1',text)
            continue
        if args.fault:
            if rank == 1 or args.fault in ('site', 'abort', 'ticket_site'):
                assert codes[rank] == 3, (rank, codes)
                assert re.search(r'fault-result: rank=\d+ calls=\d+ error=(?:PeerLost|Timeout|Mismatch|Aborted|CollectiveFailed) after_ms=\d+', text), text
            elif args.fault == 'kill':
                assert codes[rank] == 137, codes
            else:
                assert codes[rank] == 0, codes
            continue
        if args.early_rx:
            assert 'bulk_rdma early_rx=1' in text, 'The immutable native bundle does not support early receive readiness'
        assert 'bulk validation: bad words 0' in text
        if args.producer_tiles > 1 and args.inplace:
            assert re.search(r'tile-gpu-validation: rank=\d+ tiles='+str(args.producer_tiles)+r' cases=24 delayed_producer=1 bad=0', text), 'Missing actual partial producer validation'
        if args.producer_fence == 'host_signal':
            assert 'bulk_rdma producer_fence=host_signal coherent=1' in text
        capabilities = [json.loads(line) for line in text.splitlines() if line.startswith('{"harness_abi"')]
        assert len(capabilities) == 1 and capabilities[0]['harness_abi'] >= 2
        assert capabilities[0]['inplace'] and capabilities[0]['bulk_samples']
        assert args.schedule in capabilities[0].get('bulk_schedulers', ['round_robin'])
        if args.producer_poll_us:assert capabilities[0].get('bulk_producer_pacing')
        if args.bulk_progress == 'worker':
            assert 'bulk_rdma persistent progress worker' in text
        if args.inflight == 2:
            assert capabilities[0].get('bulk_tickets')
            assert re.search(r'ticket-gpu-validation: rank=\d+ cases=24 bad=0', text)
        assert text.count(' B wall to consumer:') == capabilities[0]['bulk_cases']
        samples = [json.loads(line) for line in text.splitlines() if line.startswith('{"kind":"bulk_sample"')]
        assert len(samples) == capabilities[0]['bulk_cases'] * (args.reps + args.warmups)
        with args.prefix.with_name(args.prefix.name + f'-rank{rank}.samples.jsonl').open('x') as output:
            identity = json.loads((W / 'deploy' / args.bundle / 'DEPLOY.json').read_text())
            for sample in samples:
                sample.update(mode=args.modes, chunk_mib=args.chunk_mib, window=args.window,
                              bundle=args.bundle, bulk_progress=args.bulk_progress, inflight=args.inflight, signal_every=args.signal_every, schedule=args.schedule, producer_poll_us=args.producer_poll_us, runtime_commit=identity['commit'], harness=capabilities[0])
                output.write(json.dumps(sample) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('memory', 'engine', 'qual', 'pair', 'collective', 'collective-pair'))
    parser.add_argument('--bundle', default='bulk-rdma-v1')
    parser.add_argument('--producer-poll-us',type=int,choices=(0,10,25,50),default=0)
    parser.add_argument('--schedule', choices=('round_robin', 'oldest_first'), default='round_robin')
    parser.add_argument('--inflight', type=int, choices=(1, 2), default=1)
    parser.add_argument('--signal-every', type=int, choices=(1, 4, 8), default=1)
    parser.add_argument('--bulk-progress', choices=('inline', 'worker'), default='inline')
    parser.add_argument('--modes', default='legacy,rdma_dma')
    parser.add_argument('--sizes', default='4096,16384,32768,65536')
    parser.add_argument('--reps', type=int, default=1)
    parser.add_argument('--warmups', type=int, default=5)
    parser.add_argument('--layouts', choices=('single', 'both'), default='single')
    parser.add_argument('--chunk-mib', type=int, choices=(2, 4, 8), default=4)
    parser.add_argument('--window', type=int, choices=(2, 4, 8), default=4)
    parser.add_argument('--binary', type=Path)
    parser.add_argument('--prefix', type=Path)
    parser.add_argument('--sweep', action='store_true')
    parser.add_argument('--reference-results', type=Path)
    parser.add_argument('--inplace', action='store_true')
    parser.add_argument('--early-rx', action='store_true')
    parser.add_argument('--producer-tiles',type=int,choices=(1,2,4),default=1)
    parser.add_argument('--producer-fence',choices=('event','host_signal'),default='event')
    parser.add_argument('--tile-fault',choices=('duplicate','out_of_order','abort','close','kill','withheld'))
    parser.add_argument('--fault', choices=('kill', 'stall', 'site', 'abort', 'close', 'ticket_site'))
    parser.add_argument('--fault-gate', action='store_true')
    parser.add_argument('--post-sizes', help='Additional uncached numerical checks after API qualification')
    args = parser.parse_args()
    if args.early_rx and (args.modes != 'rdma_dmabuf' or args.bulk_progress != 'worker' or args.inflight != 2 or args.producer_poll_us):
        raise ValueError('Early RX requires an archived direct two-ticket worker bundle with poll0')
    if args.tile_fault and(args.fault or args.inflight!=2 or args.producer_tiles!=4 or not args.inplace or args.modes!='rdma_dmabuf'):
        raise ValueError('Partial failure gates require4tile in-place direct two-ticket mode')
    if args.fault=='ticket_site'and(args.inflight!=2 or args.modes!='rdma_dmabuf'):raise ValueError('Ticket fault requires direct two-ticket mode')
    if args.phase == 'pair':
        pair_probe(args.binary, args.prefix)
        return
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.bundle):
        raise ValueError('Literal bundle names only')
    modes = args.modes.split(',')
    if not all(mode in ('legacy', 'rdma_dma', 'rdma_dmabuf') for mode in modes):
        raise ValueError('Unknown bulk mode')
    if args.phase == 'collective-pair':
        assert len(modes) == 1
        pair_collective(args)
        return
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    rid = 'bulk-' + stamp + '-' + args.phase
    source = W / 'worktree'
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip()
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=source, text=True).strip():
        raise RuntimeError('Commit source before experiments')
    with Window(rid) as window:
        window.sample(rid)
        if args.phase == 'memory':
            binary = W / 'scripts' / ('bulk-memory-' + commit[:12])
            command = ['bash', '-c', 'source "$HOME/tfp/env.sh"; exec systemd-run --user --scope --quiet '
                       '-p CPUQuota=200% -p MemoryHigh=2G -p MemoryMax=4G '
                       'taskset -c 8,9 nice -n 19 ionice -c3 "$ROCM_PATH/bin/hipcc" '
                       '--offload-arch=gfx1151 -O2 -std=c++17 "$1" -libverbs -lhsa-runtime64 -o "$2"',
                       'compile-probe', str(source / 'tools/dsv41-hip/bulk_memory_probe.hip'), str(binary)]
            if binary.exists():
                raise FileExistsError('Preserve immutable probe: ' + str(binary))
            window.run(command, 'compile-probe', 120, W, minimum=300)
            window.run(['scp', '-q', str(binary), 'node0:tfp/prefill-optimization/scripts/'], 'copy-probe', 30, W)
            prefix = W / 'results' / rid
            window.run([sys.executable, __file__, 'pair', '--binary', str(binary), '--prefix', str(prefix)],
                       'memory-gate', 270, W, minimum=300)
            (W / 'results' / (rid + '-identity.json')).write_text(json.dumps(dict(
                source_commit=commit, binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                limits='Visibility gate uses its own single-write QP; not exact engine bulk protocol or engine throughput'), indent=2))
        elif args.phase == 'collective':
            identity = json.loads((W / 'deploy' / args.bundle / 'DEPLOY.json').read_text())
            measurements = []
            for mode in modes:
                settings = [(args.chunk_mib, args.window)]
                if args.sweep and mode != 'legacy':
                    settings = [(chunk, depth) for chunk in (2, 4, 8) for depth in (2, 4, 8)]
                for chunk, depth in settings:
                    for inplace in ([False, True] if args.layouts == 'both' else [args.inplace]):
                        layout = 'inplace' if inplace else 'separate'
                        prefix = W / 'results' / f'{rid}-{mode}-c{chunk}-w{depth}-{layout}'
                        command = [sys.executable, __file__, 'collective-pair', '--bundle', args.bundle,
                                   '--modes', mode, '--bulk-progress', args.bulk_progress if mode == 'rdma_dmabuf' else 'inline', '--producer-poll-us', str(args.producer_poll_us if mode == 'rdma_dmabuf' and args.bulk_progress == 'worker' else 0), '--inflight', str(args.inflight if mode == 'rdma_dmabuf' else 1), '--schedule', args.schedule if mode == 'rdma_dmabuf' and args.inflight == 2 else 'round_robin', '--signal-every', str(args.signal_every if mode != 'legacy' else 1), '--chunk-mib', str(chunk), '--window', str(depth),
                                   '--reps', str(args.reps), '--warmups', str(args.warmups), '--prefix', str(prefix)]
                        if args.binary:
                            command += ['--binary', str(args.binary)]
                        if inplace:
                            command += ['--inplace']
                        window.run(command, f'{mode}-c{chunk}-w{depth}-{layout}', 150, W, minimum=150)
                        measurements.append(dict(mode=mode, chunk_mib=chunk, window=depth, inplace=inplace, prefix=str(prefix)))
            (W / 'results' / (rid + '-identity.json')).write_text(json.dumps(dict(
                bundle=identity, measurements=measurements, diagnostic=False,
                limits='Exact engine transport without model; producer data populated by CPU/H2D, independent GPU visibility gate required'), indent=2))
        else:
            dest = W / 'deploy' / args.bundle
            identity = json.loads((dest / 'DEPLOY.json').read_text())
            launches = []
            for mode in modes:
                run = rid + '-' + mode
                if args.fault_gate:
                    for fault in ('kill', 'stall', 'site', 'abort', 'close'):
                        command = [sys.executable, __file__, 'collective-pair', '--bundle', args.bundle,
                                   '--modes', mode, '--bulk-progress', args.bulk_progress if mode == 'rdma_dmabuf' else 'inline', '--producer-poll-us', str(args.producer_poll_us if mode == 'rdma_dmabuf' and args.bulk_progress == 'worker' else 0), '--inflight', str(args.inflight if mode == 'rdma_dmabuf' else 1), '--schedule', args.schedule if mode == 'rdma_dmabuf' and args.inflight == 2 else 'round_robin', '--signal-every', str(args.signal_every if mode != 'legacy' else 1), '--chunk-mib', str(args.chunk_mib), '--window', str(args.window),
                                   '--reps', '1', '--prefix', str(W / 'results' / (run + '-fault-' + fault)), '--fault', fault]
                        if args.binary:
                            command += ['--binary', str(args.binary)]
                        window.run(command, 'fault-' + mode + '-' + fault, 150, W, minimum=300)
                if args.binary:
                    # This phase runs before loading the private model, under the same watchdog and GPU locks.
                    command = [sys.executable, __file__, 'collective-pair', '--bundle', args.bundle,
                               '--modes', mode, '--bulk-progress', args.bulk_progress if mode == 'rdma_dmabuf' else 'inline', '--producer-poll-us', str(args.producer_poll_us if mode == 'rdma_dmabuf' and args.bulk_progress == 'worker' else 0), '--inflight', str(args.inflight if mode == 'rdma_dmabuf' else 1), '--schedule', args.schedule if mode == 'rdma_dmabuf' and args.inflight == 2 else 'round_robin', '--signal-every', str(args.signal_every if mode != 'legacy' else 1), '--chunk-mib', str(args.chunk_mib), '--window', str(args.window),
                               '--reps', '30', '--prefix', str(W / 'results' / (run + '-isolated')),
                               '--binary', str(args.binary)]
                    if args.inplace:
                        command += ['--inplace']
                    window.run(command, 'isolated-' + mode, 150, W, minimum=300)
                base = (W / 'config/slots-4352.conf').read_text()
                base += f"\nDEPLOY_DIR='$HOME/tfp/prefill-optimization/deploy/{args.bundle}'\nCOLL_STATS=1\nLOGITS_SHA=1\n"
                for rank in (0, 1):
                    wrap = (f'/usr/bin/env TF_COLL_BULK={mode} TF_COLL_BULK_PROGRESS={args.bulk_progress if mode == "rdma_dmabuf" else "inline"} TF_COLL_BULK_CHUNK_MIB={args.chunk_mib} '
                            f'TF_COLL_BULK_WINDOW={args.window} TF_COLL_BULK_PRODUCER_POLL_US={args.producer_poll_us if mode=="rdma_dmabuf"and args.bulk_progress=="worker"else 0} TF_COLL_BULK_INFLIGHT={args.inflight if mode == "rdma_dmabuf" else 1} TF_COLL_BULK_SCHED={args.schedule if mode == "rdma_dmabuf" and args.inflight == 2 else "round_robin"} TF_COLL_BULK_SIGNAL_EVERY={args.signal_every if mode != "legacy" else 1}')
                    if rank == 0:
                        wrap += ' /home/vivian/tfp/bin/enable-dashboard.sh'
                    base += f'\nWRAP{rank}="{wrap}"\n'
                config = W / 'config' / (run + '.conf')
                config.write_text(base)
                launches.append(dict(run=run,mode=mode,producer_poll_us=args.producer_poll_us if mode=="rdma_dmabuf"and args.bulk_progress=="worker"else 0,progress=args.bulk_progress if mode=='rdma_dmabuf'else'inline',inflight=args.inflight if mode=='rdma_dmabuf'else 1,schedule=args.schedule if mode=='rdma_dmabuf'and args.inflight==2 else'round_robin',signal_every=args.signal_every if mode!='legacy'else 1,config=str(config),config_sha256=hashlib.sha256(config.read_bytes()).hexdigest()))
                window.run(['scp', '-q', str(config), 'node0:tfp/prefill-optimization/config/'], 'copy-' + mode, 30, W)
                window.start(config, run)
                output = W / 'results' / (run + '.jsonl')
                if args.phase == 'qual':
                    cases = ('health,probe,repeat,stream_equal,short,system_multi,tools,json,thinking,stop,max_tokens,'
                             'seeded,concurrent,cancel,replay_boundary,drafts,drafts_budget,drafts_eos,drafts_cancel,drafts_accounting')
                    window.run([sys.executable, str(source / 'tools/dsv41-hip/qual/serve_qual.py'),
                                'http://192.168.100.79:8181', str(W / 'results' / (run + '-qual.json')),
                                '--model', 'DeepSeek V4.1 Flash', '--context', '1046510', '--drafts', '1', '--long', '1',
                                '--cases', cases], 'qual-' + mode, 240, W, minimum=180)
                    for script, extra in [('mixed_check.py', []), ('multi_prefill_check.py', []),
                                          ('vision_check.py', ['--boundary']),
                                          ('boundary_check.py', ['--reference', str(W / 'results/extended-20261204T053057Z-traffic-baseline-boundary.json')])]:
                        name = script.removesuffix('.py')
                        window.run([sys.executable, str(W / 'scripts' / script), '--output',
                                    str(W / 'results' / (run + '-' + name + '.json')), *extra],
                                   name + '-' + mode, 240, W, minimum=180)
                    if args.post_sizes:
                        window.run([sys.executable, str(W / 'scripts/prefill_bench.py'), '--url', 'http://192.168.100.79:8181',
                                    '--inputs', str(W / 'benchmarks/inputs'), '--sizes', args.post_sizes, '--reps', '1',
                                    '--max-tokens', '64', '--label', args.bundle + '-' + mode + '-post-qual', '--output', str(output)],
                                   'post-qual-' + mode, 600, W, minimum=240)
                else:
                    window.run([sys.executable, str(W / 'scripts/prefill_bench.py'), '--url', 'http://192.168.100.79:8181',
                                '--inputs', str(W / 'benchmarks/inputs'), '--sizes', args.sizes, '--reps', str(args.reps),
                                '--max-tokens', '64', '--label', args.bundle + '-' + mode, '--output', str(output)],
                               'measure-' + mode, 600, W, minimum=180)
                window.stop(config, run)
                window.run(['scp', '-q', f'node0:tfp/prefill-optimization/runs/{run}/rank0.log',
                            str(W / 'profiles' / (run + '-rank0.log'))], 'log-' + mode, 30, W)
                (W / 'profiles' / (run + '-rank1.log')).write_bytes((W / 'runs' / run / 'rank1.log').read_bytes())
                rows = [json.loads(line) for line in output.read_text().splitlines()] if output.exists() else []
                reference = {r['prompt_tokens']: r for r in (json.loads(line) for line in args.reference_results.read_text().splitlines())} if args.reference_results else {}
                for row in rows:
                    row.update(source_commit=identity['commit'], resource_run=rid, mode=mode,
                               chunk_mib=args.chunk_mib, window=args.window, producer_poll_us=args.producer_poll_us if mode=="rdma_dmabuf"and args.bulk_progress=="worker"else 0, bulk_progress=args.bulk_progress if mode == "rdma_dmabuf" else "inline", inflight=args.inflight if mode == "rdma_dmabuf" else 1, signal_every=args.signal_every if mode != "legacy" else 1, schedule=args.schedule if mode == "rdma_dmabuf" and args.inflight==2 else "round_robin", diagnostic=False,
                               config_sha256=hashlib.sha256(config.read_bytes()).hexdigest())
                    assert row['cached_tokens'] == 0
                    if row['prompt_tokens'] in reference:
                        expected = reference[row['prompt_tokens']]
                        assert row['input_sha256'] == expected['input_sha256']
                        assert row['token_ids_sha256'] == expected['token_ids_sha256']
                if rows:
                    output.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            (W/'results'/(rid+'-identity.json')).write_text(json.dumps(dict(bundle=identity,phase=args.phase,launches=launches),indent=2))
    print(json.dumps(dict(run=rid, phase=args.phase, restored=True)), flush=True)


if __name__ == '__main__':
    main()
