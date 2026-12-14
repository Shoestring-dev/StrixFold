#!/usr/bin/env python3
"""Two-host known-pattern/failure checks for the CPU-origin RC channel; run inside an offline Window."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from research_window import W


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bundle', required=True)
    p.add_argument('--fault', choices=('none', 'site', 'close'), default='none')
    p.add_argument('--prefix', type=Path, required=True)
    a = p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', a.bundle):
        raise ValueError('Literal immutable bundle name required')
    processes, files = [], []
    try:
        for rank, device in ((0, 'rocep197s0'), (1, 'rocep195s0')):
            output = a.prefix.with_name(a.prefix.name+f'-rank{rank}.log').open('x')
            files.append(output)
            script = ('set -e; source "$HOME/tfp/env.sh"; exec timeout --kill-after=5 30 '
                      'flock -E 75 -w 10 /var/tmp/halo-gpu.lock /usr/bin/time -f '
                      "'{\"kind\":\"resources\",\"user_s\":%U,\"system_s\":%S,\"wall_s\":%e,\"rss_kib\":%M}' "
                      f'env TF_RDMA_DEVICES={device} TF_RDMA_GID_INDEX=3 '
                      f'"$HOME/tfp/prefill-optimization/deploy/{a.bundle}/native-hip/test/tf-dsv41-coll-check" '
                      f'{rank} 10.44.0.1 29860 --host-aux {a.fault}')
            command = ['ssh', '-o', 'BatchMode=yes', 'node0', 'bash', '-s'] if rank == 0 else ['bash', '-s']
            child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            child.stdin.write(script.encode())
            child.stdin.close()
            processes.append(child)
        deadline = time.monotonic()+40
        while not all(child.poll() is not None for child in processes):
            if any(child.poll() not in (None, 0) for child in processes):
                raise RuntimeError('Auxiliary rank failed: '+str([child.poll() for child in processes]))
            if time.monotonic() > deadline:
                raise TimeoutError('Auxiliary pair deadline')
            time.sleep(.05)
        if any(child.returncode for child in processes):
            raise RuntimeError('Auxiliary rank returned nonzero')
    finally:
        for child in processes:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=10)
        for output in files:
            output.close()
    rows = {}
    for rank in (0, 1):
        rows[rank] = [json.loads(line) for line in a.prefix.with_name(a.prefix.name+f'-rank{rank}.log').read_text().splitlines()
                      if line.startswith('{')]
        kinds = {row.get('kind') for row in rows[rank]}
        if a.fault == 'none':
            if 'aux_complete' not in kinds or sum(row.get('kind') == 'aux_case' for row in rows[rank]) != 14:
                raise RuntimeError('Incomplete exact-pattern series')
        elif ('aux_fault_injected' if a.fault == 'close' and rank == 0 else 'aux_fault_seen') not in kinds:
            raise RuntimeError('Expected failure did not surface')
    a.prefix.with_suffix('.json').write_text(json.dumps(dict(bundle=a.bundle, fault=a.fault, passed=True, ranks=rows), indent=2))
    print(json.dumps(dict(fault=a.fault, passed=True, cases=14 if a.fault=='none' else 1)), flush=True)


if __name__ == '__main__':
    main()
