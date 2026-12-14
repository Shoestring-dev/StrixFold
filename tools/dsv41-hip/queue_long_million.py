#!/usr/bin/env python3
"""Serialize the explicitly approved million-token trials after the smaller suite restores service."""
import argparse,subprocess,sys,time
from pathlib import Path
from research_window import validate_extended_window

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--upstream-log',type=Path,required=True)
    p.add_argument('--benchmark-source',type=Path,required=True);p.add_argument('--approval',type=Path,required=True);a=p.parse_args()
    validate_extended_window(a.approval,40,1000000)
    deadline=time.monotonic()+8*3600
    while time.monotonic()<deadline:
        text=a.upstream_log.read_text()if a.upstream_log.exists()else''
        if 'Traceback (most recent call last)'in text:raise RuntimeError('Smaller suite failed; inspect its recovery before any million-token work')
        if 'LONG PRODUCTION SUITE COMPLETE; captured service restored.'in text:break
        time.sleep(2)
    else:raise RuntimeError('Upstream wait expired; no million-token request was started')
    validate_extended_window(a.approval,40,1000000)
    subprocess.run([sys.executable,str(a.benchmark_source/'tools/dsv41-hip/long_production_suite.py'),
        '--sizes','1000000','--blocks','2','--approval',str(a.approval),'--run'],cwd=a.benchmark_source,check=True)

if __name__=='__main__':main()
