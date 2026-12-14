#!/usr/bin/env python3
"""Recompute the recorded pilot on CPU from committed evidence; no APIs, models or devices."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from index_rows_results import aggregate, markdown


def main():
    tools = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=tools/'performance/snapshots/dma-index-rows-20261211')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--markdown', type=Path)
    args = parser.parse_args()
    for path in (args.output, args.markdown):
        if path is not None and path.exists():
            raise FileExistsError('Preserve existing results: '+str(path))
    evidence = args.evidence.resolve()
    hashes = json.loads((evidence/'SHA256SUMS.json').read_text())
    for name, expected in hashes.items():
        path = (evidence/name).resolve()
        if not path.is_relative_to(evidence):
            raise ValueError('Evidence path leaves the archive')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError('Evidence checksum mismatch: '+name)
    with tempfile.TemporaryDirectory(prefix='index-rows-replay-') as directory:
        workspace = Path(directory)
        for category in ('results', 'receipts', 'profiles'):
            target = workspace/category
            target.mkdir()
            for path in sorted((evidence/category).iterdir()):
                if path.suffix == '.gz':
                    with gzip.open(path, 'rb') as inp, (target/path.stem).open('xb') as out:
                        shutil.copyfileobj(inp, out, 1024*1024)
                else:
                    shutil.copy2(path, target/path.name)
        for path in (evidence/'artifact-metadata').glob('*.DEPLOY.json'):
            target = workspace/'deploy'/path.name.removesuffix('.DEPLOY.json')
            target.mkdir(parents=True)
            shutil.copy2(path, target/'DEPLOY.json')
        runs = sorted(path.name.removesuffix('-summary.json') for path in (workspace/'results').glob('*-summary.json'))
        if len(runs) != 4:
            raise ValueError('Expected all four pilot summaries')
        report = aggregate(runs, workspace, tools)
        recorded = json.loads((evidence/'index-rows-final-analysis-20261211.json').read_text())
        def effects(value):
            return [{key: row[key] for key in ('control', 'candidate', 'tokens', 'windows',
                     'throughput_gain_percent', 'ttft_change_percent', 'orders', 'balanced_AB_and_BA')}
                    for row in value['comparisons']]
        if effects(report) != effects(recorded) or any(w['errors'] for w in report['windows']):
            raise RuntimeError('Replayed effects or qualification gates differ from the recorded pilot')
        report['replay'] = dict(evidence=str(evidence), checksums_verified=len(hashes),
                               recorded_effects_equal=True, GPU_execution=False, API_calls=False,
                               note='Temporary raw-file paths are provenance only; their contents remain in committed evidence.')
        with args.output.open('x') as output:
            json.dump(report, output, indent=2)
            output.write('\n')
        if args.markdown:
            with args.markdown.open('x') as output:
                output.write(markdown(report))
    print(json.dumps(dict(passed=True, output=str(args.output), windows=len(runs),
                          recorded_effects_equal=True, GPU_execution=False, API_calls=False)))


if __name__ == '__main__':
    main()
