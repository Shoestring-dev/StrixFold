#!/usr/bin/env python3
"""Compare eight simultaneous deterministic replies with their isolated token arrays."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

P = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('serve_qual', P / 'qual/serve_qual.py')
Q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Q)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://192.168.100.79:8181')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    Q.A = SimpleNamespace(url=args.url, model='DeepSeek V4.1 Flash', drafts=1)
    prompts = [
        'Explain why the sky is blue in two short sentences.',
        'Name three rivers in Europe.', 'Name three mountains in Asia.',
        'Write a Python function that returns the square of an integer.',
        'Explain how a heat pump works in two sentences.',
        'Count from 1 to 30 separated by commas.',
        'List the first ten prime numbers.', 'Describe photosynthesis in two sentences.',
    ]
    def chat(prompt, draft=True):
        return Q.chat(Q.user(prompt), thinking=False, max_tokens=64, draft=draft)
    solo = [chat(p) for p in prompts]
    plain = [chat(p, False) for p in prompts]
    barrier = threading.Barrier(8)
    def together(prompt):
        barrier.wait(timeout=20)
        return chat(prompt)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        concurrent = list(pool.map(together, prompts))
    wall = time.monotonic() - started
    checks = []
    for p, a, b, c in zip(prompts, solo, plain, concurrent):
        ok = all(r.get('status') == 200 and r.get('ids') is not None for r in (a, b, c))
        ok = ok and a['ids'] == b['ids'] == c['ids']
        checks.append({'prompt': p, 'passed': ok, 'solo': a, 'plain': b, 'concurrent': c})
    out = {'schema': 'strixfold-concurrency/1', 'wall_s': wall, 'streams': 8,
           'aggregate_tokens_per_wall_s': sum(r.get('usage', {}).get('completion_tokens', 0) for r in concurrent) / wall,
           'passed': all(x['passed'] for x in checks), 'checks': checks}
    args.output.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ('passed', 'streams', 'wall_s', 'aggregate_tokens_per_wall_s')}), flush=True)
    if not out['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
