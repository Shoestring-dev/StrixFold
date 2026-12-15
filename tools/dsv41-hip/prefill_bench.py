#!/usr/bin/env python3
"""Exact-token cold completions with independently validated engine timers."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time
import urllib.request


def get(url, path):
    with urllib.request.urlopen(url + path, timeout=20) as r:
        data = r.read().decode()
        return json.loads(data) if path != '/v1/metrics' else metrics(data)


def post(url, path, body):
    request = urllib.request.Request(url + path, json.dumps(body).encode(),
                                     {'Content-Type': 'application/json'})
    return urllib.request.urlopen(request, timeout=1800)


def metrics(body):
    result = {}
    for line in body.splitlines():
        if line and not line.startswith('#'):
            key, value = line.split()[:2]
            if '{' not in key:
                result[key] = float(value)
    return result


def prepare(url, directory, sizes):
    directory.mkdir(parents=True, exist_ok=True)
    for size in sizes:
        out = directory / f'{size}.json'
        if out.exists():
            continue
        rng = random.Random(20261203 + size)
        lines = [f'Record {i}: transaction {rng.randrange(100000, 999999)}, '
                 f'latency {rng.randrange(1, 5000)} microseconds, '
                 f'status {rng.choice(["pending", "complete", "failed"])}.\n'
                 for i in range(size // 15 + 200)]
        text = f'Prefill investigation size {size}, seed 20261203.\n' + ''.join(lines)
        with post(url, '/tokenize', {'messages': [{'role': 'user', 'content': text}],
                                   'thinking': False}) as r:
            ids = json.load(r)['tokens']
        if len(ids) < size:
            raise ValueError('Insufficient generated tokens')
        # Raw completion API accepts IDs: identical token arrays across candidates.
        out.write_text(json.dumps(ids[:size]))
        print(f'prepared {size} tokens', flush=True)


def run(url, ids, label, max_tokens=64, draft=True):
    before = get(url, '/v1/metrics')
    # SSE completion can reach the client before the server releases its running gauge.
    deadline = time.monotonic() + 5
    while before.get('tensorfold:requests_running') or before.get('tensorfold:requests_waiting'):
        if time.monotonic() >= deadline:
            raise RuntimeError('Engine is not idle')
        time.sleep(0.05)
        before = get(url, '/v1/metrics')
    health = get(url, '/health')
    if before.get('tensorfold:requests_running') or before.get('tensorfold:requests_waiting'):
        raise RuntimeError('Engine is not idle')
    if len(ids) + max_tokens > health['context_length']:
        raise ValueError('Prompt plus output exceeds advertised context')
    payload = {'model': health['model'], 'prompt': ids, 'max_tokens': max_tokens,
               'temperature': 0, 'thinking': False, 'draft': draft,
               'return_token_ids': True,
               'stream': True, 'stream_options': {'include_usage': True}}
    first = None
    usage = {}
    extras = {}
    text = []
    events = []
    wall_start_ns = time.time_ns()
    started = time.monotonic()
    with post(url, '/v1/completions', payload) as r:
        for line in r:
            if not line.startswith(b'data: '):
                continue
            data = line[6:].strip()
            if data == b'[DONE]':
                break
            event = json.loads(data)
            if event.get('error'):
                raise RuntimeError(event['error'])
            if event.get('usage'):
                usage = event['usage']
            for key in ('tensorfold', 'speculative', 'id'):
                if key in event:
                    extras[key] = event[key]
            for choice in event.get('choices', []):
                part = choice.get('text') or ''
                if part:
                    at = time.monotonic() - started
                    if first is None:
                        first = at
                    events.append(at)
                    text.append(part)
    wall = time.monotonic() - started
    after = get(url, '/v1/metrics')
    deadline = time.monotonic() + 5
    while after.get('tensorfold:request_latency_seconds_count', 0) == before.get('tensorfold:request_latency_seconds_count', 0):
        if time.monotonic() >= deadline:
            raise RuntimeError('Request metrics did not finalize')
        time.sleep(0.05)
        after = get(url, '/v1/metrics')
    delta = {k: after[k] - before.get(k, 0) for k in after}
    count = delta.get('tensorfold:request_prefill_seconds_count')
    if count != 1 or delta.get('tensorfold:request_latency_seconds_count') != 1:
        raise RuntimeError(f'Cannot attribute metric deltas: completed request count={count}')
    cached = usage.get('prompt_tokens_details', {}).get('cached_tokens')
    total = usage.get('prompt_tokens')
    if total != len(ids) or cached is None or first is None:
        raise RuntimeError(f'Invalid usage/timing: {usage}')
    prefill = delta['tensorfold:request_prefill_seconds_sum']
    direct = extras.get('tensorfold', {}).get('prefill_seconds')
    if direct is not None and abs(direct - prefill) > 0.00001:
        raise RuntimeError(f'Request and aggregate prefill timers differ: {direct} vs {prefill}')
    uncached = total - cached
    completion = ''.join(text)
    token_ids = extras.get('tensorfold', {}).get('token_ids')
    return {'schema': 'strixfold-prefill-bench/1', 'label': label,
            'wall_time': time.time(), 'wall_start_ns': wall_start_ns,
            'token_ids_sha256': hashlib.sha256(json.dumps(token_ids).encode()).hexdigest() if token_ids is not None else None,
            'input_sha256': hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            'prompt_tokens': total, 'cached_tokens': cached, 'uncached_tokens': uncached,
            'engine_prefill_seconds': prefill, 'engine_prefill_tps': uncached / prefill if prefill > 0 else None,
            'ttft_seconds': first, 'ttft_derived_tps': uncached / first, 'wall_seconds': wall,
            'decode_seconds': delta.get('tensorfold:request_decode_seconds_sum'),
            'completion_text': completion, 'completion_sha256': hashlib.sha256(completion.encode()).hexdigest(),
            'usage': usage, 'extras': extras, 'metric_delta': delta,
            'health_before': health, 'event_times_seconds': events, 'draft': draft}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--url', default='http://127.0.0.1:8080')
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--sizes', default='4096,8192,16384,32768')
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--output', type=Path)
    p.add_argument('--label', default='baseline')
    p.add_argument('--reps', type=int, default=3)
    p.add_argument('--max-tokens', type=int, default=64)
    p.add_argument('--plain', action='store_true')
    args = p.parse_args()
    sizes = [int(s) for s in args.sizes.split(',')]
    if args.prepare:
        prepare(args.url, args.inputs, sizes)
        return
    if args.output is None:
        p.error('--output is required for measurement')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        for size in sizes:
            ids = json.loads((args.inputs / f'{size}.json').read_text())
            for rep in range(args.reps):
                result = run(args.url, ids, args.label, args.max_tokens, not args.plain)
                result['repetition'] = rep
                f.write(json.dumps(result) + '\n')
                f.flush()
                print(json.dumps({k: result[k] for k in ('label', 'prompt_tokens', 'cached_tokens',
                    'engine_prefill_seconds', 'engine_prefill_tps', 'ttft_seconds', 'completion_sha256')}), flush=True)
                if result['cached_tokens']:
                    raise RuntimeError('Cold benchmark reused prompt tokens; result is not a cold sample')


if __name__ == '__main__':
    main()
