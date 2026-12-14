"""Synthetic offline aggregation regressions; no dataset, API, GPU or lifecycle access."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import dma_request_resources
import index_rows_results as analysis


TOOLS = Path(__file__).resolve().parent
NATIVE = '01cbd3e6a0bdd803c25a28f2f16b8497e9236ce9'


class IndexRowsResultsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in ('results', 'receipts', 'profiles', 'deploy/candidate'):
            (self.root/name).mkdir(parents=True)
        self.run = 'synthetic-index-AB'
        self.ids = [42, 7]
        self.digest = hashlib.sha256(json.dumps(self.ids).encode()).hexdigest()
        self.write(self.root/'deploy/candidate/DEPLOY.json', dict(commit=NATIVE))
        self.fixture()

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value))

    def request_path(self, mode='B', repetition=1):
        return self.root/'results'/f'{self.run}-{mode}-131072-{repetition}.json'

    def fixture(self, candidate_mode='1'):
        blocks = []
        self.resources = []
        for mode, index_mode in (('A', '0'), ('B', candidate_mode)):
            environment = dict(TF_COLL_BULK='rdma_dmabuf', TF_DS_PREFILL_INDEX_ROWS=index_mode)
            blocks.append(dict(mode=mode, bundle='candidate',
                               effective=[dict(rank=rank, effective=environment) for rank in (0, 1)]))
            for repetition in (0, 1):
                duration = (100 if mode == 'A' else 90) + (100 if repetition == 0 else 0)
                row = dict(schema='strixfold-prefill-bench/1', mode=mode,
                           prompt_tokens=131072, cached_tokens=0, uncached_tokens=131072,
                           engine_prefill_seconds=duration, engine_prefill_tps=131072/duration,
                           ttft_seconds=duration+1, ttft_derived_tps=131072/(duration+1),
                           decode_seconds=1, warmup=repetition == 0, repetition=repetition,
                           bundle='candidate', settings={'TF_DS_PREFILL_INDEX_ROWS': index_mode},
                           wall_start_ns=(1000*(mode == 'B')+300*repetition)*10**9,
                           input_sha256='same-input', token_ids_sha256=self.digest,
                           extras={'tensorfold': {'token_ids': self.ids}}, usage={'completion_tokens': 2})
                path = self.request_path(mode, repetition)
                self.write(path, row)
                if repetition:
                    self.resources.extend(dict(request=path.name, host=host, rdma_error_deltas={},
                        mem_available_min_gib=12, sampled_seconds=duration-2,
                        process_io_deltas={'read_bytes': 1024}) for host in ('andromeda', 'vivian'))
            for rank in (0, 1):
                lines = [json.dumps(dict(prompt_logits=True, rows=131072, sha256='same-full-fp32'))
                         for _ in range(2)] if rank == 0 else []
                if mode == 'B' and index_mode != '0':
                    lines.append('traffic_submitted phase=prompt_index path=bulk_dmabuf calls=2 bytes=8388608')
                    if index_mode == 'check':
                        lines.extend(f'prefill_index_rows verified: rank={rank} layer=2 start=65536 rows=2048 indices=1048576'
                                     for _ in range(2))
                (self.root/'profiles'/f'{self.run}-{mode}-rank{rank}.log').write_text('\n'.join(lines)+'\n')
        # Derive check-mode suppression from the actual row settings, even if a controller omitted its flag.
        self.write(self.root/'results'/f'{self.run}-summary.json',
                   dict(run=self.run, order='AB', controller_commit='synthetic-controller',
                        blocks=blocks, full_logits_equal=True))
        self.write(self.root/'receipts'/f'{self.run}-window.json', dict(restored=True, finished=True))

    def aggregate(self):
        # Resource arithmetic has its own tests. These minimal complete records isolate aggregation gates.
        with patch.object(dma_request_resources, 'analyze', return_value=dict(records=copy.deepcopy(self.resources))), \
             patch.object(dma_request_resources, 'W', self.root), \
             patch.object(analysis, 'augment_resources'):
            return analysis.aggregate([self.run], self.root, TOOLS)

    def test_exact_normal_split_compares_only_measured_rows(self):
        report = self.aggregate()
        window = report['windows'][0]
        self.assertEqual(window['errors'], [])
        self.assertTrue(window['eligible_for_timing_comparison'])
        self.assertEqual(len(report['comparisons']), 1)
        comparison = report['comparisons'][0]
        self.assertAlmostEqual(comparison['throughput_gain_percent']['percent'], 100*(100/90-1))
        self.assertFalse(comparison['balanced_AB_and_BA'])
        self.assertIsNone(comparison['throughput_gain_percent']['ci95_percent'])
        self.assertEqual(window['blocks']['B']['profile']['native_commit'], NATIVE)
        self.assertEqual(window['blocks']['B']['profile']['label'], 'merged-source-01cb-index-on')
        context = window['blocks']['A']['contexts']['131072']
        self.assertEqual(context['measured']['uncached_prefill_tps']['median'], 131072/100)
        self.assertEqual(context['warmups']['uncached_prefill_tps']['median'], 131072/200)
        self.assertEqual(window['blocks']['B']['index_route_proof'][0]['bytes'], 8388608)
        self.assertIn('merged-source-01cb-index-on', analysis.markdown(report))

    def test_check_mode_never_contributes_a_speedup(self):
        self.fixture(candidate_mode='check')
        report = self.aggregate()
        window = report['windows'][0]
        self.assertEqual(window['errors'], [])
        self.assertTrue(window['correctness_only'])
        self.assertFalse(window['eligible_for_timing_comparison'])
        self.assertEqual(report['comparisons'], [])
        self.assertEqual(window['blocks']['B']['index_route_proof'][1]['exact_index_checks'], 2)

    def test_missing_or_inconsistent_tokens_and_cache_reuse_reject_timing(self):
        path = self.request_path()
        original = json.loads(path.read_text())
        for problem in ('missing_ids', 'empty_ids', 'hash', 'count', 'boolean_count', 'cache'):
            bad = copy.deepcopy(original)
            if problem == 'missing_ids':
                del bad['extras']['tensorfold']['token_ids']
            elif problem == 'empty_ids':
                bad['extras']['tensorfold']['token_ids'] = []
            elif problem == 'hash':
                bad['token_ids_sha256'] = 'wrong'
            elif problem == 'count':
                bad['usage']['completion_tokens'] = 3
            elif problem == 'boolean_count':
                bad['usage']['completion_tokens'] = True
            else:
                bad['cached_tokens'] = 1
            self.write(path, bad)
            with self.subTest(problem=problem):
                report = self.aggregate()
                self.assertTrue(report['windows'][0]['errors'])
                self.assertFalse(report['windows'][0]['eligible_for_timing_comparison'])
                self.assertEqual(report['comparisons'], [])

    def add_extra_logit(self):
        path = self.root/'profiles'/f'{self.run}-B-rank0.log'
        with path.open('a') as output:
            output.write(json.dumps(dict(prompt_logits=True, rows=131072, sha256='different-api-prompt'))+'\n')

    def functional_proofs(self):
        base = self.root/'results'
        self.write(base/f'{self.run}-B-api.json',
                   dict(summary={'pass': 19, 'fail': 0, 'skipped': 0},
                        cases=[dict(status='pass') for _ in range(19)]))
        self.write(base/f'{self.run}-B-c8.json',
                   dict(passed=True, streams=8, checks=[dict(passed=True) for _ in range(8)],
                        aggregate_tokens_per_wall_s=70))
        self.write(base/f'{self.run}-B-vision.json',
                   dict(passed=True, checks=[dict(passed=True, response={'usage': {'prompt_tokens': n}})
                                             for n in (1024, 8192)]))

    def test_extra_matching_api_logits_require_explicit_provenance(self):
        self.add_extra_logit()
        report = self.aggregate()
        self.assertTrue(any('without post-timing API provenance' in e for e in report['windows'][0]['errors']))
        self.assertEqual(report['comparisons'], [])

    def test_post_timing_api_logits_are_excluded_from_exact_timing_prefix(self):
        self.add_extra_logit()
        self.functional_proofs()
        report = self.aggregate()
        window = report['windows'][0]
        self.assertEqual(window['errors'], [])
        self.assertTrue(window['eligible_for_timing_comparison'])
        candidate = window['blocks']['B']
        self.assertEqual(candidate['logits_sequence'], ['same-full-fp32', 'same-full-fp32'])
        self.assertEqual(candidate['excluded_post_timing_matching_logit_records'], 1)
        self.assertTrue(all(p['passed'] for p in candidate['functional_gates'].values()))
        self.assertEqual(len(report['comparisons']), 1)

    def test_failed_functional_proof_or_missing_long_resource_coverage_rejects_timing(self):
        self.functional_proofs()
        path = self.root/'results'/f'{self.run}-B-c8.json'
        self.write(path, dict(passed=False, streams=8, checks=[]))
        report = self.aggregate()
        self.assertEqual(report['comparisons'], [])
        self.assertTrue(any('post-timing c8 proof' in e for e in report['windows'][0]['errors']))
        self.functional_proofs()
        self.resources.pop()
        report = self.aggregate()
        self.assertEqual(report['comparisons'], [])
        self.assertTrue(any('resource coverage' in e for e in report['windows'][0]['errors']))


if __name__ == '__main__':
    unittest.main()
