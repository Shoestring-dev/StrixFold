"""Offline proof that eligible prefill index gathers actually used DMA-BUF on both ranks."""
import re


def verify_logs(rank_logs, mode, sizes):
    if mode not in ('0', '1', 'check') or len(rank_logs) != 2 or not sizes:
        raise ValueError('Two rank logs, a declared mode and prompt sizes are required')
    result = []
    for rank, text in enumerate(rank_logs):
        traffic = re.findall(r'traffic_submitted phase=prompt_index path=(\w+) calls=(\d+) bytes=(\d+)', text)
        checks = re.findall(r'prefill_index_rows verified: rank=(\d+) layer=(\d+) start=(\d+) rows=(\d+) indices=(\d+)', text)
        if 'prefill index rows mismatch' in text:
            raise ValueError('Selected indices differ from the original full-row result')
        calls = sum(int(row[1]) for row in traffic)
        byte_count = sum(int(row[2]) for row in traffic)
        if any(path != 'bulk_dmabuf' for path, _, _ in traffic):
            raise ValueError('Index payload used a staging or fallback route')
        if mode == '0' and (calls or checks):
            raise ValueError('Control unexpectedly ran partitioned indexing')
        if mode != '0' and max(sizes) >= 131072 and (calls == 0 or byte_count == 0):
            raise ValueError('Long-context candidate did not execute the index optimization')
        if mode == 'check' and (len(checks) != calls or any(int(c[0]) != rank for c in checks)):
            raise ValueError('Every gather on each rank must have an exact-index verification')
        if mode != 'check' and checks:
            raise ValueError('Timing results contain reference/check work')
        result.append(dict(rank=rank, calls=calls, bytes=byte_count, exact_index_checks=len(checks)))
    if result[0]['calls'] != result[1]['calls'] or result[0]['bytes'] != result[1]['bytes']:
        raise ValueError('Ranks disagree about the number or volume of index gathers')
    return result
