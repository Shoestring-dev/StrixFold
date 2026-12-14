#!/usr/bin/env python3
"""Offline DMA index-row aggregation. Reads saved artifacts only; never contacts devices or APIs.

Example: python3 index_rows_results.py RUN_CONTROL RUN_CHECK RUN_AB RUN_BA \
  --output results/index-rows-analysis.json --markdown reports/index-rows-analysis.md
Outputs are exclusive-created; failed/incomplete windows are retained but excluded from speedup claims.
"""
import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys

DEFAULT_W = Path.home() / 'tfp/prefill-optimization'
COMMITS = {'19e0e7d66b3': 'original-production', '7c845b73210d': 'current-production-7c',
           '01cbd3e6a0bd': 'merged-source-01cb'}


def load(path):
    return json.loads(path.read_text())


def fingerprint(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stats(values):
    values = list(values)
    return dict(n=len(values), median=statistics.median(values), minimum=min(values), maximum=max(values),
                stdev=statistics.stdev(values) if len(values) > 1 else None) if values else None


def profile(workspace, bundle, settings):
    metadata = load(workspace/'deploy'/bundle/'DEPLOY.json')
    commit = metadata.get('bin_commit', metadata['commit'])
    base = next((v for k, v in COMMITS.items() if commit.startswith(k)), 'unknown-native-'+commit[:12])
    mode = settings.get('TF_DS_PREFILL_INDEX_ROWS', '0') or '0'
    if mode not in ('0', '1', 'check'):
        raise ValueError('Unknown index mode')
    return dict(label=base+'-index-'+{'0': 'off', '1': 'on', 'check': 'check'}[mode],
                native_commit=commit, bundle=bundle, index_mode=mode, experimental_settings=settings)


def row_summary(rows):
    return dict(samples=len(rows), uncached_prefill_tps=stats(r['engine_prefill_tps'] for r in rows),
                ttft_seconds=stats(r['ttft_seconds'] for r in rows),
                engine_prefill_seconds=stats(r['engine_prefill_seconds'] for r in rows),
                end_to_end_ttft_derived_tps=stats(r['ttft_derived_tps'] for r in rows),
                decode_seconds=stats(r['decode_seconds'] for r in rows if r.get('decode_seconds') is not None))


def augment_resources(records, rows, workspace, run):
    """Add UMA residency, pressure and whole-NVMe counters at the helper's same interior bounds."""
    if not records:
        return
    samples = {h:[json.loads(line) for line in (workspace/'profiles'/f'{run}-{h}.jsonl').read_text().splitlines()]
               for h in ('andromeda','vivian')}
    requests = {Path(r['raw_file']).name:r for r in rows}
    def disks(text):
        return {p[2]:int(p[5])*512 for line in (text or '').splitlines()
                if len(p:=line.split())>=14 and p[2].startswith('nvme') and 'p' not in p[2]}
    def pressure(text):
        return {p[0]:dict(field.split('=',1) for field in p[1:]) for line in (text or '').splitlines()
                if (p:=line.split()) and all('=' in f for f in p[1:])}
    for record in records:
        row = requests[record['request']]
        end = row['wall_start_ns']+int(row['ttft_seconds']*1e9)
        start = end-int(row['engine_prefill_seconds']*1e9)
        active = [s for s in samples[record['host']] if start<s['wall_ns']<end]
        if len(active)<2:
            continue
        first,last=active[0],active[-1]
        dt=(last['wall_ns']-first['wall_ns'])/1e9
        for key in ('mem_info_gtt_used','mem_info_vram_used'):
            values=[int(g[key]) for s in active for g in s['gpu'].values() if g.get(key) is not None]
            record[key+'_max_bytes']=max(values) if values else None
        da,db=disks(first.get('diskstats')),disks(last.get('diskstats'))
        record['host_nvme_read_bytes_delta']={k:v-da[k] for k,v in db.items() if k in da}
        record['host_nvme_read_mib_s']={k:v/dt/2**20 for k,v in record['host_nvme_read_bytes_delta'].items()}
        pressures=[pressure(s.get('psi_memory')) for s in active]
        record['memory_pressure']={}
        for kind in ('some','full'):
            values=[float(p[kind]['avg10']) for p in pressures if kind in p and 'avg10' in p[kind]]
            left,right=pressures[0].get(kind,{}),pressures[-1].get(kind,{})
            record['memory_pressure'][kind]=dict(avg10_max_percent=max(values) if values else None,
                total_microseconds_delta=int(right['total'])-int(left['total']) if 'total' in left and 'total' in right else None)
        for dev,counters in last.get('rdma',{}).items():
            for key,value in counters.items():
                change=value-first.get('rdma',{}).get(dev,{}).get(key,value)
                if change and re.search(r'err|retry|retrans|discard|drop|timeout|nak|out_of_buffer',key):
                    record['rdma_error_deltas'][dev+'/'+key]=change


def aggregate_run(run, workspace, resource_module, verify_logs, exact_output_key):
    errors, warnings, sources, rows = [], [], {}, []
    report = dict(run=run, errors=errors, warnings=warnings, blocks={}, resources=None)
    summary_path = workspace/'results'/(run+'-summary.json')
    state_path = workspace/'receipts'/(run+'-window.json')
    summary = load(summary_path) if summary_path.exists() else {}
    state = load(state_path) if state_path.exists() else {}
    report['controller_commit'] = summary.get('controller_commit')
    report['order'] = summary.get('order')
    report['restored'] = state.get('restored', False)
    report['correctness_only'] = summary.get('correctness_only', False)
    if not summary:
        errors.append('Missing completed trial summary')
    if not (state.get('restored') and state.get('finished') and not state.get('work_error') and not state.get('recovery_errors')):
        errors.append('Window incomplete, failed, or restoration unverified')
    if not summary.get('full_logits_equal'):
        errors.append('Controller did not establish full FP32 equality')
    for path in (summary_path, state_path):
        if path.exists():
            sources[str(path)] = fingerprint(path)
    for path in sorted((workspace/'results').glob(run+'-*.json')):
        match = re.fullmatch(re.escape(run)+r'-([AB])-(\d+)-(\d+)\.json', path.name)
        if not match:
            continue
        r = load(path)
        if 'engine_prefill_seconds' not in r:
            errors.append('Incomplete request: '+path.name)
            continue
        mode, size, repetition = match.groups()
        size, repetition = int(size), int(repetition)
        if r.get('mode') != mode or r.get('repetition') != repetition or r.get('warmup') != (repetition == 0):
            errors.append('Incomplete or inconsistent row annotation: '+path.name)
        if r['prompt_tokens'] != size or r.get('cached_tokens') != 0 or r.get('uncached_tokens') != size:
            errors.append('Wrong prompt or cached token accounting: '+path.name)
        if r['engine_prefill_seconds'] <= 0 or not math.isclose(size/r['engine_prefill_seconds'], r['engine_prefill_tps'], rel_tol=1e-10):
            errors.append('Invalid engine throughput: '+path.name)
        try:
            exact_output_key(r)
        except RuntimeError as error:
            errors.append(str(error)+': '+path.name)
        r = dict(r, raw_file=str(path), mode=mode, repetition=repetition, warmup=repetition == 0)
        rows.append(r)
        sources[str(path)] = fingerprint(path)
    if not rows:
        errors.append('No raw request records')
    for mode in ('A', 'B'):
        block_rows = sorted((r for r in rows if r['mode'] == mode), key=lambda r:r['wall_start_ns'])
        blocks = [b for b in summary.get('blocks', []) if b.get('mode') == mode and 'bundle' in b]
        if not block_rows:
            errors.append('No request records for mode '+mode)
            continue
        settings = block_rows[0].get('settings', {})
        bundle = block_rows[0].get('bundle') or (blocks[0]['bundle'] if blocks else None)
        block = dict(requests=[dict(raw_file=r['raw_file'], tokens=r['prompt_tokens'], warmup=r['warmup'], repetition=r['repetition'],
                                   input_sha256=r.get('input_sha256'), generated_tokens_sha256=r.get('token_ids_sha256')) for r in block_rows])
        report['blocks'][mode] = block
        try:
            block['profile'] = profile(workspace, bundle, settings)
            if block['profile']['index_mode'] == 'check':
                report['correctness_only'] = True
            if any(r.get('bundle') != bundle or r.get('settings') != settings for r in block_rows):
                raise ValueError('Bundle/settings vary within one process')
            effective = blocks[0]['effective'] if len(blocks) == 1 else []
            if sorted(e['rank'] for e in effective) != [0, 1] or any(e['effective'].get('TF_COLL_BULK') != 'rdma_dmabuf' for e in effective):
                raise ValueError('Missing actual two-rank DMA-BUF environment proof')
            if any(any(e['effective'].get(k) != v for k,v in settings.items()) for e in effective):
                raise ValueError('Actual experimental settings differ from row settings')
            logs = []
            for rank in (0, 1):
                path = workspace/'profiles'/f'{run}-{mode}-rank{rank}.log'
                sources[str(path)] = fingerprint(path)
                logs.append(path.read_text())
            functional = {}
            for kind in ('api','c8','vision'):
                path = workspace/'results'/f'{run}-{mode}-{kind}.json'
                if not path.exists():
                    continue
                sources[str(path)] = fingerprint(path)
                proof = load(path)
                if kind == 'api':
                    passed = (proof.get('summary',{}).get('fail') == 0
                              and proof.get('summary',{}).get('skipped') == 0
                              and len(proof.get('cases',[])) == 19
                              and all(c.get('status') == 'pass' for c in proof['cases']))
                    functional[kind] = dict(passed=passed, summary=proof.get('summary'))
                elif kind == 'c8':
                    passed = (proof.get('passed') is True and proof.get('streams') == 8
                              and len(proof.get('checks',[])) == 8 and all(c.get('passed') is True for c in proof['checks']))
                    functional[kind] = dict(passed=passed, streams=proof.get('streams'),
                        aggregate_tokens_per_wall_s=proof.get('aggregate_tokens_per_wall_s'))
                else:
                    passed = (proof.get('passed') is True and len(proof.get('checks',[])) == 2
                              and all(c.get('passed') is True for c in proof['checks'])
                              and any(c.get('response',{}).get('usage',{}).get('prompt_tokens',0)>4096 for c in proof['checks']))
                    functional[kind] = dict(passed=passed, image_cases=len(proof.get('checks',[])))
                if not passed:
                    errors.append(mode+': failed or incomplete post-timing '+kind+' proof')
            if functional:
                block['functional_gates'] = functional
            sizes = sorted({r['prompt_tokens'] for r in block_rows})
            block['index_route_proof'] = verify_logs(logs, block['profile']['index_mode'], sizes)
            bad = r'prefill index rows mismatch|IndexRowsMismatch|DeviceFault|GPU memory aperture|Memory access fault by GPU|hipError|OutOfMemory'
            if any(re.search(bad, text, flags=re.I) for text in logs):
                raise ValueError('GPU/index error marker in rank logs')
            entries = [json.loads(line) for line in logs[0].splitlines() if line.startswith('{"prompt_logits"')]
            entries = [e for e in entries if e['rows'] in sizes]
            if len(entries)>len(block_rows):
                # The trial runs explicit functional probes only after its complete timed request block.
                # Their prompts can share a token count with a timing fixture; they are never timing samples.
                if 'api' not in functional:
                    raise ValueError('Unexpected additional matching logit rows without post-timing API provenance')
                block['excluded_post_timing_matching_logit_records'] = len(entries)-len(block_rows)
                entries = entries[:len(block_rows)]
            if [e['rows'] for e in entries] != [r['prompt_tokens'] for r in block_rows]:
                raise ValueError('Prompt-end full-FP32 records do not match request sequence')
            for r, entry in zip(block_rows, entries):
                r['full_logits_sha256'] = entry['sha256']
            block['logits_sequence'] = [e['sha256'] for e in entries]
        except (ValueError, KeyError, OSError, TypeError) as error:
            errors.append(mode+': '+str(error))
        block['contexts'] = {str(n):dict(measured=row_summary([r for r in block_rows if r['prompt_tokens']==n and not r['warmup']]),
                                        warmups=row_summary([r for r in block_rows if r['prompt_tokens']==n and r['warmup']]))
                             for n in sorted({r['prompt_tokens'] for r in block_rows})}
    for n in sorted({r['prompt_tokens'] for r in rows}):
        same = [r for r in rows if r['prompt_tokens'] == n]
        for key in ('input_sha256', 'token_ids_sha256', 'full_logits_sha256'):
            values = [r.get(key) for r in same]
            if not all(values) or len(set(values)) != 1:
                errors.append(f'{n}: unequal or missing {key} across repeats and both modes')
        counts = [{r['repetition'] for r in same if r['mode']==mode} for mode in ('A','B')]
        if counts[0] != counts[1] or 0 not in counts[0] or len(counts[0]) < 2:
            errors.append(f'{n}: unpaired repetitions or absent declared warmup')
    try:
        resource_module.W = workspace
        report['resources'] = resource_module.analyze(run)
        resource_rows = report['resources']['records']
        augment_resources(resource_rows, rows, workspace, run)
        if any(r['rdma_error_deltas'] for r in resource_rows):
            errors.append('Nonzero sampled RDMA error/retry/discard deltas')
        if any(r['mem_available_min_gib'] < 8 for r in resource_rows):
            errors.append('Available-memory floor violated')
        covered = {(r['request'], r['host']) for r in resource_rows}
        missing = [(Path(r['raw_file']).name, h) for r in rows if not r['warmup']
                   for h in ('andromeda','vivian') if (Path(r['raw_file']).name,h) not in covered]
        if missing:
            warnings.append(dict(resource_sampling_gaps=missing, explanation='Interior 1s intervals can miss short requests; never infer zero traffic/errors from absent samples.'))
            long_requests={Path(r['raw_file']).name for r in rows if not r['warmup'] and r['prompt_tokens']>=32768}
            if any(name in long_requests for name,host in missing):
                errors.append('Missing per-host resource coverage for a measured >=32K request')
        for r in resource_rows:
            dt = r['sampled_seconds']
            r['process_read_mean_mib_s'] = r['process_io_deltas'].get('read_bytes',0)/dt/2**20
    except (ValueError, KeyError, OSError, TypeError, ZeroDivisionError) as error:
        errors.append('Resource analysis: '+str(error))
    report['source_sha256'] = sources
    report['eligible_for_timing_comparison'] = not errors and not report['correctness_only']
    return report, rows


def aggregate(runs, workspace, tools):
    sys.path.insert(0, str(tools))
    import dma_request_resources
    from dma_gain_trial import exact_output_key
    from index_rows_qualification import verify_logs
    from performance_regression import interval
    windows, raw, groups = [], {}, {}
    for run in runs:
        window, rows = aggregate_run(run, workspace, dma_request_resources, verify_logs, exact_output_key)
        windows.append(window)
        raw[run] = rows
        if not window['eligible_for_timing_comparison']:
            continue
        a, b = [window['blocks'][m]['profile'] for m in ('A','B')]
        for n in sorted({r['prompt_tokens'] for r in rows}):
            modes = {m:sorted((r for r in rows if r['mode']==m and r['prompt_tokens']==n and not r['warmup']), key=lambda r:r['repetition']) for m in ('A','B')}
            key = (json.dumps(a,sort_keys=True), json.dumps(b,sort_keys=True), n)
            group = groups.setdefault(key, dict(control=a, candidate=b, tokens=n, windows=[], throughput_log_effects=[], ttft_log_effects=[]))
            group['windows'].append(run)
            group['throughput_log_effects'].append(statistics.mean(math.log(y['engine_prefill_tps']/x['engine_prefill_tps']) for x,y in zip(modes['A'],modes['B'])))
            group['ttft_log_effects'].append(statistics.mean(math.log(y['ttft_seconds']/x['ttft_seconds']) for x,y in zip(modes['A'],modes['B'])))
    comparisons = []
    for group in groups.values():
        group['throughput_gain_percent'] = interval(group.pop('throughput_log_effects'))
        group['ttft_change_percent'] = interval(group.pop('ttft_log_effects'))
        group['orders'] = [w['order'] for w in windows if w['run'] in group['windows']]
        group['balanced_AB_and_BA'] = set(group['orders']) == {'AB','BA'}
        comparisons.append(group)
    return dict(schema='strixfold-index-row-analysis/1', created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                windows=windows, comparisons=comparisons,
                original_production_reference='19e0e7d66b3871b05ffea02f7f80d0ef652c1a66',
                current_production_reference='7c845b73210d63aa71094fb6385dc3afce703ac8',
                limits=['Read-only analysis; no API, device, HCA or lifecycle operations.',
                        'Engine uncached prefill throughput and end-to-end TTFT are distinct metrics.',
                        'Declared filesystem warmups are retained separately; prompt caches must report zero reused tokens.',
                        'Check-mode timing never contributes a speedup comparison. Failed/incomplete windows are retained and excluded.',
                        'Independent restarted windows are statistical clusters; two windows provide weak confidence. Repeats within one process are not independent clusters.',
                        'Resource intervals are interior approximate 1s samples. Port counters, CPU, disk and swap overlap and are not additive critical-path phases.',
                        'GTT, VRAM and host available memory overlap on UMA; do not add them. Whole-NVMe reads are host-wide, not exclusively Engram.',
                        'No subtraction or combination of historical original-to-7c percentages with new merged-source measurements.'])


def markdown(report):
    lines = ['# DMA-on index-row measurements', '', 'Check-mode and failed windows are excluded from speedup claims.', '',
             '| Window | Order | Restored | Timing eligible | Errors |', '|---|---|---|---|---|']
    for w in report['windows']:
        lines.append(f"| {w['run']} | {w['order']} | {w['restored']} | {w['eligible_for_timing_comparison']} | {'; '.join(w['errors'])} |")
    lines += ['', '| Window/mode | Native profile | Tokens | Measured t/s median [min,max] | TTFT median s [min,max] | Warmup t/s |', '|---|---|---:|---|---|---|']
    def show(s):
        return f"{s['median']:.3f} [{s['minimum']:.3f}, {s['maximum']:.3f}]" if s else 'absent'
    for w in report['windows']:
        for mode, b in w['blocks'].items():
            for n, c in b.get('contexts',{}).items():
                lines.append(f"| {w['run']}/{mode} | {b.get('profile',{}).get('label','unknown')} | {n} | {show(c['measured']['uncached_prefill_tps'])} | {show(c['measured']['ttft_seconds'])} | {show(c['warmups']['uncached_prefill_tps'])} |")
    lines += ['', 'Positive throughput gain means faster; positive TTFT change means slower. CIs cluster by restarted window. See JSON for raw file hashes, numerical/route gates and per-request host resource/error deltas.', '']
    for c in report['comparisons']:
        lines.append(f"- {c['tokens']} tokens, {c['control']['label']} → {c['candidate']['label']}: throughput {c['throughput_gain_percent']['percent']:+.3f}%, TTFT {c['ttft_change_percent']['percent']:+.3f}%; {len(c['windows'])} windows, AB/BA balanced={c['balanced_AB_and_BA']}.")
    lines += ['', *('- '+s for s in report['limits']), '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--workspace', type=Path, default=DEFAULT_W)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--markdown', type=Path)
    args = parser.parse_args()
    if len(set(args.runs)) != len(args.runs) or any(not re.fullmatch('[A-Za-z0-9_-]+', r) for r in args.runs):
        raise ValueError('Unique literal run IDs are required')
    for path in (args.output, args.markdown):
        if path is not None and path.exists():
            raise FileExistsError('Preserve previous output: '+str(path))
    report = aggregate(args.runs, args.workspace, args.source/'tools/dsv41-hip')
    with args.output.open('x') as output:
        json.dump(report, output, indent=2);output.write('\n')
    if args.markdown:
        with args.markdown.open('x') as output:
            output.write(markdown(report))
    print(json.dumps(dict(output=str(args.output), windows=len(report['windows']),
                          eligible_windows=sum(w['eligible_for_timing_comparison'] for w in report['windows']),
                          failed_or_incomplete=[w['run'] for w in report['windows'] if w['errors']], comparisons=len(report['comparisons']))))


if __name__ == '__main__':
    main()
