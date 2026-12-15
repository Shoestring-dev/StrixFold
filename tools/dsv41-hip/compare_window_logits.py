#!/usr/bin/env python3
"""Compare TF_DS_WINDOW_LOGITS files offline with bounded working memory.

Format: little-endian u32 rows, u32 vocab, u64 start, i32 ids[rows+1],
f32 logits[rows,vocab]. Directories must describe one prompt without overlapping
absolute positions. Comparisons join absolute positions and require identical
teacher-forced input/target IDs. Row/vocabulary caps are explicit in the result.
"""
import argparse
from array import array
import heapq
import json
import math
from pathlib import Path
import struct
import sys


def headers(path):
    path = Path(path)
    files = [path] if path.is_file() else sorted(path.glob('*.bin'))
    if not files:
        raise ValueError('No window-logit files: ' + str(path))
    result = []
    for file in files:
        state = file.stat()
        with file.open('rb') as stream:
            header = stream.read(16)
        if len(header) != 16:
            raise ValueError('Truncated header: ' + str(file))
        rows, vocab, start = struct.unpack('<IIQ', header)
        expected = 16 + (rows + 1) * 4 + rows * vocab * 4
        if not 0 < rows <= 2**20 or not 0 < vocab <= 2**20 or state.st_size != expected:
            raise ValueError('Invalid header or file length: ' + str(file))
        result.append(dict(path=file, rows=rows, vocab=vocab, start=start,
                           bytes=state.st_size, mtime_ns=state.st_mtime_ns,
                           data_offset=16 + (rows+1)*4))
    result.sort(key=lambda h: h['start'])
    for before, after in zip(result, result[1:]):
        if before['start'] + before['rows'] > after['start']:
            raise ValueError('Ambiguous overlapping positions; use a separate directory per prompt')
    return result


def rows(files):
    for file in files:
        with file['path'].open('rb') as stream:
            for row in range(file['rows']):
                stream.seek(16 + row * 4)
                ids = stream.read(8)
                if len(ids) != 8:
                    raise ValueError('Truncated teacher-forced IDs')
                yield dict(position=file['start']+row, ids=struct.unpack('<ii', ids),
                           file=file, stream=stream,
                           offset=file['data_offset']+row*file['vocab']*4)


def floats(raw):
    values = array('f')
    values.frombytes(raw)
    if sys.byteorder != 'little':
        values.byteswap()
    return values


def numbers(raw):
    values = array('I')
    values.frombytes(raw)
    if sys.byteorder != 'little':
        values.byteswap()
    return values


def add_top(heap, value, column, k):
    if math.isnan(value):
        return
    item = (value, -column)
    if len(heap) < k:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)


def margin(ranking):
    if len(ranking) < 2:
        return None
    value = ranking[0][0] - ranking[1][0]
    return value if math.isfinite(value) else None


def compare(a, b, max_rows=64, max_vocab=0, topk=10, samples=8, relative_floor=1e-6):
    if max_rows < 0 or max_vocab < 0 or not 1 <= topk <= 64 or not 0 <= samples <= 128:
        raise ValueError('Invalid comparison caps; zero means unlimited rows/vocabulary')
    if not math.isfinite(relative_floor) or relative_floor <= 0:
        raise ValueError('relative_floor must be finite and positive')
    left, right = headers(a), headers(b)
    if len({h['vocab'] for h in left+right}) != 1:
        raise ValueError('Vocabulary headers disagree')
    vocab = left[0]['vocab']
    columns = min(max_vocab, vocab) if max_vocab else vocab
    count = dict(compared_rows=0, compared_values=0, finite_pairs=0, bitwise_mismatches=0,
                 nan_a=0, nan_b=0, nan_mismatches=0, positive_inf_a=0, positive_inf_b=0,
                 negative_inf_a=0, negative_inf_b=0, nonfinite_mismatches=0,
                 unmatched_rows_a=0, unmatched_rows_b=0, top1_comparable_rows=0,
                 top1_equal_rows=0, topk_equal_ordered_rows=0)
    squared = relative_squared = max_abs = max_relative = overlap_sum = 0.0
    max_at = None
    row_samples = []
    margin_stats = {mode: dict(rows=0, minimum=None, maximum=None, sum=0.0) for mode in ('a', 'b')}
    iterator_a, iterator_b = rows(left), rows(right)
    row_a, row_b = next(iterator_a, None), next(iterator_b, None)
    row_cap_reached = False
    try:
        while row_a is not None or row_b is not None:
            if max_rows and count['compared_rows'] >= max_rows:
                row_cap_reached = True
                break
            if row_b is None or (row_a is not None and row_a['position'] < row_b['position']):
                count['unmatched_rows_a'] += 1
                row_a = next(iterator_a, None)
                continue
            if row_a is None or row_b['position'] < row_a['position']:
                count['unmatched_rows_b'] += 1
                row_b = next(iterator_b, None)
                continue
            if row_a['ids'] != row_b['ids']:
                raise ValueError('Teacher-forced input/target IDs disagree at position ' + str(row_a['position']))
            heaps = [[], []]
            row_different = 0
            for first in range(0, columns, 4096):
                width = min(4096, columns-first)
                buffers = []
                for row in (row_a, row_b):
                    row['stream'].seek(row['offset'] + first*4)
                    raw = row['stream'].read(width*4)
                    if len(raw) != width*4:
                        raise ValueError('Truncated logits')
                    buffers.append(raw)
                values_a, values_b = map(floats, buffers)
                bits_a, bits_b = map(numbers, buffers)
                square_terms, relative_terms = [], []
                for local, (va, vb, ba, bb) in enumerate(zip(values_a, values_b, bits_a, bits_b)):
                    column = first+local
                    add_top(heaps[0], va, column, topk)
                    add_top(heaps[1], vb, column, topk)
                    different = ba != bb
                    count['bitwise_mismatches'] += different
                    row_different += different
                    for mode, value in (('a', va), ('b', vb)):
                        if math.isnan(value):
                            count['nan_'+mode] += 1
                        elif value == math.inf:
                            count['positive_inf_'+mode] += 1
                        elif value == -math.inf:
                            count['negative_inf_'+mode] += 1
                    if math.isfinite(va) and math.isfinite(vb):
                        count['finite_pairs'] += 1
                        error = abs(va-vb)
                        relative = error / max(abs(va), abs(vb), relative_floor)
                        square_terms.append(error*error)
                        relative_terms.append(relative*relative)
                        if error > max_abs:
                            max_abs = error
                            max_at = dict(position=row_a['position'], column=column,
                                          input_id=row_a['ids'][0], target_id=row_a['ids'][1])
                        max_relative = max(max_relative, relative)
                    else:
                        count['nan_mismatches'] += math.isnan(va) != math.isnan(vb)
                        count['nonfinite_mismatches'] += different
                squared += math.fsum(square_terms)
                relative_squared += math.fsum(relative_terms)
            rankings = [sorted(heap, reverse=True) for heap in heaps]
            ids = [[-item[1] for item in ranking] for ranking in rankings]
            count['top1_comparable_rows'] += bool(ids[0] and ids[1])
            count['top1_equal_rows'] += bool(ids[0] and ids[1] and ids[0][0] == ids[1][0])
            count['topk_equal_ordered_rows'] += bool(ids[0] and ids[1] and ids[0] == ids[1])
            overlap_sum += len(set(ids[0]) & set(ids[1])) / min(topk, columns)
            margins = [margin(ranking) for ranking in rankings]
            for mode, value in zip(('a', 'b'), margins):
                if value is not None:
                    stat = margin_stats[mode]
                    stat['rows'] += 1
                    stat['sum'] += value
                    stat['minimum'] = value if stat['minimum'] is None else min(stat['minimum'], value)
                    stat['maximum'] = value if stat['maximum'] is None else max(stat['maximum'], value)
            if len(row_samples) < samples:
                row_samples.append(dict(position=row_a['position'], input_id=row_a['ids'][0],
                    target_id=row_a['ids'][1], bitwise_mismatches=row_different,
                    topk_ids_a=ids[0], topk_ids_b=ids[1], margin_a=margins[0], margin_b=margins[1]))
            count['compared_rows'] += 1
            count['compared_values'] += columns
            row_a, row_b = next(iterator_a, None), next(iterator_b, None)
    finally:
        iterator_a.close()
        iterator_b.close()
    if not count['compared_rows']:
        raise ValueError('No aligned absolute positions to compare')
    for file in left+right:
        state = file['path'].stat()
        if state.st_size != file['bytes'] or state.st_mtime_ns != file['mtime_ns']:
            raise ValueError('Input dump changed during comparison')
    for stat in margin_stats.values():
        total = stat.pop('sum')
        stat['mean'] = total / stat['rows'] if stat['rows'] else None
    complete = not row_cap_reached and not count['unmatched_rows_a'] and not count['unmatched_rows_b']
    full_scope = complete and columns == vocab
    file_meta = lambda hs: [{k: str(v) if k == 'path' else v for k, v in h.items() if k != 'data_offset'} for h in hs]
    return dict(schema='strixfold-window-logit-comparison/1', inputs=dict(a=file_meta(left), b=file_meta(right)),
        limits=dict(max_rows=max_rows, max_vocab=max_vocab, columns_compared=columns, vocab=vocab,
                    row_cap_reached=row_cap_reached, complete_alignment=complete, full_scope=full_scope,
                    chunk_columns=4096, topk=topk, relative_floor=relative_floor,
                    topk_scope='full-vocabulary' if columns == vocab else 'compared-vocabulary-prefix',
                    nonfinite_policy='NaNs counted and excluded from ranking; infinities rank normally; error moments use finite pairs only'),
        counts=count, comparison_byte_exact=count['bitwise_mismatches'] == 0,
        full_byte_exact=count['bitwise_mismatches'] == 0 if full_scope else None,
        all_compared_values_finite=count['finite_pairs'] == count['compared_values'],
        max_absolute_error=max_abs if count['finite_pairs'] else None, max_absolute_error_at=max_at,
        rms_error=math.sqrt(squared/count['finite_pairs']) if count['finite_pairs'] else None,
        max_symmetric_relative_error=max_relative if count['finite_pairs'] else None,
        rms_symmetric_relative_error=math.sqrt(relative_squared/count['finite_pairs']) if count['finite_pairs'] else None,
        mean_topk_overlap=overlap_sum/count['compared_rows'], margins=margin_stats, row_samples=row_samples)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--a', type=Path, required=True)
    parser.add_argument('--b', type=Path, required=True)
    parser.add_argument('--max-rows', type=int, default=64, help='0 compares every aligned row')
    parser.add_argument('--max-vocab', type=int, default=0, help='0 compares the full vocabulary')
    parser.add_argument('--topk', type=int, default=10)
    parser.add_argument('--samples', type=int, default=8)
    parser.add_argument('--relative-floor', type=float, default=1e-6)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = compare(args.a, args.b, args.max_rows, args.max_vocab, args.topk, args.samples, args.relative_floor)
    body = json.dumps(result, indent=2, allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as out:
            out.write(body)
    print(body, end='')
