#!/usr/bin/env python3
"""Prepare frozen local code/docs inputs through the CPU-only tokenizer endpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import urllib.request

SIZES = (4096, 8192, 16384, 32768, 65536, 131072, 262144)
SEEDS = (20261205, 20261206, 20261207)
SOURCE = '092453d22ca4ace209cff0842633384d4e20f38d'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError('Refuse changed existing fixture: ' + str(path))
    else:
        with path.open('xb') as f:
            f.write(data)


def tokenize(url, text):
    body = json.dumps(dict(messages=[dict(role='user', content=text)], thinking=False)).encode()
    req = urllib.request.Request(url + '/tokenize', data=body, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)['tokens']


def prepare(output, url):
    source = Path(__file__).resolve().parents[2]
    records = []
    for family, directory_name, suffix in (('code', 'zig/src/families/dsv41', '.zig'),
                                           ('docs', 'tools/dsv41-hip', '.md')):
        paths = [p for p in subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', SOURCE, '--',
                                                     directory_name], cwd=source, text=True).splitlines()
                 if p.endswith(suffix)]
        if not paths:
            raise ValueError('Empty source corpus')
        contents = {p: subprocess.check_output(['git', 'show', SOURCE + ':' + p], cwd=source) for p in paths}
        for seed in SEEDS:
            directory = output / family / str(seed)
            meta = directory / 'corpus.json'
            if meta.exists():
                saved = json.loads(meta.read_text())
                if saved['source_commit'] != SOURCE:
                    raise ValueError('Different source pin')
                ids = json.loads((directory / 'full-tokens.json').read_text())
            else:
                order = sorted(paths)
                random.Random(seed).shuffle(order)
                parts = [f'Read this {family} collection and summarize its main technical points.\n\n']
                members = []
                for p in order:
                    parts.append('\n\n--- ' + p + ' ---\n\n' + contents[p].decode())
                    members.append(dict(path=p, sha256=digest(contents[p])))
                    if sum(map(len, parts)) >= 1250000:
                        break
                for repetitions in range(1, 5):
                    text = ''.join(parts) * repetitions + '\n\nSummarize the collection in a short paragraph.\n'
                    ids = tokenize(url, text)
                    if len(ids) >= max(SIZES) + 128:
                        break
                else:
                    raise ValueError(f'Corpus too short: {family}, {seed}: {len(ids)}')
                write(directory / 'text.txt', text.encode())
                write(directory / 'full-tokens.json', json.dumps(ids).encode())
                saved = dict(schema='strixfold-realtext/1', source_commit=SOURCE, family=family, seed=seed,
                             text_sha256=digest(text.encode()), members=members, full_tokens=len(ids), repetitions=repetitions,
                             python=sys.version, tokenizer_url=url,
                             limits='Frozen local source/documents; no private chat capture. Exact-ID slices retain the final128 template/question tokens; they are not a claim of identical text re-tokenization at the splice.')
                write(meta, json.dumps(saved, indent=2).encode())
            for size in SIZES:
                selected = ids[:size - 128] + ids[-128:]
                raw = json.dumps(selected).encode()
                path = directory / (str(size) + '.json')
                write(path, raw)
                records.append(dict(family=family, seed=seed, tokens=size, path=str(path), sha256=digest(raw)))
            print(f'Prepared {family} seed{seed}: {len(ids)} source tokens', flush=True)
    for size in (512, 4096):
        for case in range(32):
            seed = SEEDS[case % len(SEEDS)]
            family = 'code' if case % 2 == 0 else 'docs'
            ids = json.loads((output / family / str(seed) / 'full-tokens.json').read_text())
            at = 64 + (case * 10007) % (len(ids) - size - 256)
            selected = ids[:64] + ids[at:at + size - 192] + ids[-128:]
            raw = json.dumps(selected).encode()
            path = output / 'short' / str(size) / f'{case:02}.json'
            write(path, raw)
            records.append(dict(family='short', seed=seed, case=case, tokens=size, path=str(path), sha256=digest(raw)))
    manifest = dict(schema='strixfold-realtext-manifest/1', source_commit=SOURCE, records=records,
                    warmup='Report first-after-start separately; KV cache disabled in uncached runs; filesystem caches unpurged.')
    write(output / 'manifest.json', json.dumps(manifest, indent=2).encode())
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--url', default='http://192.168.100.79:8081')
    a = p.parse_args()
    result = prepare(a.output, a.url)
    print(json.dumps(dict(fixtures=len(result['records']), manifest=str(a.output / 'manifest.json'))))
