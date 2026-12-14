#!/usr/bin/env python3
"""Offline Andromeda-only adaptive policy build, immutable source/native copy on Vivian."""
import datetime,json
from dma_research import SOURCE,identity
from research_window import Window,W
from gain_combined_build import build

def main():
 identity();rid='dma-adaptive-build-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
 with Window(rid)as window:
  artifact=build(window,SOURCE,'dma-adaptive-cadence-v1')
  report=dict(run=rid,artifact=artifact,passed=True)
  (W/'results'/(rid+'-summary.json')).write_text(json.dumps(report,indent=2))
 print(json.dumps(report),flush=True)
if __name__=='__main__':main()
