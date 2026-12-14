#!/usr/bin/env python3
"""Read-only, bounded sampling; RDMA port_*_data units are four-byte words."""
import argparse
import json
import os
from pathlib import Path
import socket
import time

ENGINE_PIDS = None
ENGINE_REFRESH = 0.0


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def sample():
    global ENGINE_PIDS, ENGINE_REFRESH
    if ENGINE_PIDS is None or time.monotonic() - ENGINE_REFRESH >= 5:
        ENGINE_PIDS = {p.parent.name: read(p) for p in Path('/proc').glob('[0-9]*/comm')
                       if read(p) in ('tf-dsv41-lanes', 'tensorfold-nati', 'tensorfold-native')}
        ENGINE_REFRESH = time.monotonic()
    mem = {}
    for line in (read('/proc/meminfo') or '').splitlines():
        k, v = line.split(':', 1)
        if k in ('MemAvailable', 'MemFree', 'SwapFree', 'SwapTotal', 'Cached'):
            mem[k] = int(v.split()[0]) * 1024
    rdma = {}
    for p in Path('/sys/class/infiniband').glob('rocep*/ports/1'):
        if not (p.parents[1] / 'device/vendor').exists():
            continue
        counters = {}
        for sub in ('counters', 'hw_counters'):
            for f in (p / sub).glob('*'):
                value = read(f)
                if value and value.isdecimal():
                    counters[sub + '/' + f.name] = int(value)
        rdma[p.parents[1].name] = counters
    gpu = {}
    for p in Path('/sys/class/drm').glob('card*/device'):
        if not p.parent.name.removeprefix('card').isdecimal():
            continue
        gpu[p.parent.name] = {k: read(p / k) for k in (
            'gpu_busy_percent', 'mem_info_gtt_used', 'mem_info_vram_used',
            'pp_dpm_sclk', 'pp_dpm_mclk')}
        gpu[p.parent.name]['hwmon'] = {f.name: read(f) for h in (p / 'hwmon').glob('hwmon*')
            for f in h.glob('*') if f.name in ('freq1_input', 'power1_input', 'power1_average', 'temp1_input')}
    return {'wall_ns': time.time_ns(), 'monotonic_ns': time.monotonic_ns(),
            'host': socket.gethostname(), 'memory': mem, 'rdma': rdma, 'gpu': gpu,
            'psi_memory': read('/proc/pressure/memory'), 'vmstat': read('/proc/vmstat'),
            'cpu_stat': read('/proc/stat'), 'diskstats': read('/proc/diskstats'),
            'process_io': {pid: {'comm': name, 'io': read('/proc/' + pid + '/io'),
                                 'stat': read('/proc/' + pid + '/stat'),
                                 'status': read('/proc/' + pid + '/status')}
                           for pid, name in ENGINE_PIDS.items()},
            'netdev': {p.name: {k: read(p / 'statistics' / k) for k in (
                'rx_bytes', 'tx_bytes', 'rx_packets', 'tx_packets', 'rx_errors', 'tx_errors', 'rx_dropped', 'tx_dropped')}
                for p in Path('/sys/class/net').glob('enp19*s0np0')},
            'snmp': read('/proc/net/snmp'),
            'loadavg': read('/proc/loadavg')}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seconds', type=float, default=1800)
    p.add_argument('--interval', type=float, default=1)
    args = p.parse_args()
    end = time.monotonic() + args.seconds
    try:
        while time.monotonic() < end:
            print(json.dumps(sample()), flush=True)
            time.sleep(args.interval)
    except BrokenPipeError:
        os._exit(0)
