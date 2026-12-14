"""Guard benchmark attribution against asynchronous metric retirement and cache reuse."""
import io
import json
import unittest
from unittest.mock import patch

import prefill_bench as bench


class AttributionTests(unittest.TestCase):
    def measure(self, cached=0, completed=1, direct=2, retire_late=False):
        before = {'tensorfold:requests_running': 0, 'tensorfold:requests_waiting': 0,
                  'tensorfold:request_prefill_seconds_count': 0,
                  'tensorfold:request_latency_seconds_count': 0,
                  'tensorfold:request_prefill_seconds_sum': 0}
        after = dict(before, **{'tensorfold:request_prefill_seconds_count': completed,
                               'tensorfold:request_latency_seconds_count': completed,
                               'tensorfold:request_prefill_seconds_sum': 2})
        readings = [before, after]
        if retire_late:
            readings = [dict(before, **{'tensorfold:requests_running': 1}), before, before, after]
        readings = iter(readings)

        def get(url, path):
            if path == '/health':
                return {'model': 'fixture', 'context_length': 1000}
            return next(readings)

        event = {'choices': [{'text': 'ok'}], 'usage': {'prompt_tokens': 2,
                 'prompt_tokens_details': {'cached_tokens': cached}},
                 'tensorfold': {'prefill_seconds': direct}}
        stream = io.BytesIO(('data: ' + json.dumps(event) + '\n\ndata: [DONE]\n').encode())
        with patch.object(bench, 'get', get), patch.object(bench, 'post', return_value=stream), \
                patch.object(bench.time, 'sleep'):
            return bench.run('http://fixture', [1, 2], 'fixture')

    def test_engine_duration_is_independent_of_client_ttft(self):
        result = self.measure()
        self.assertEqual(result['engine_prefill_seconds'], 2)
        self.assertEqual(result['engine_prefill_tps'], 1)

    def test_cached_tokens_are_excluded_from_rate(self):
        result = self.measure(cached=1)
        self.assertEqual(result['uncached_tokens'], 1)
        self.assertEqual(result['engine_prefill_tps'], 0.5)

    def test_other_completed_requests_invalidate_attribution(self):
        with self.assertRaisesRegex(RuntimeError, 'Cannot attribute'):
            self.measure(completed=2)

    def test_request_and_metric_timer_mismatch_invalidates_sample(self):
        with self.assertRaisesRegex(RuntimeError, 'timers differ'):
            self.measure(direct=3)

    def test_late_running_gauge_and_metrics_are_allowed_to_retire(self):
        self.assertEqual(self.measure(retire_late=True)['engine_prefill_tps'], 1)


if __name__ == '__main__':
    unittest.main()
