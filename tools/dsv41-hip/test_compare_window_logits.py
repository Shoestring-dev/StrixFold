"""Synthetic CPU-only tests; no GPU, API, model or production files touched."""
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

from compare_window_logits import compare


class WindowLogitsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def dump(self, name, values, ids=None, start=100):
        path = self.root/name
        path.parent.mkdir(exist_ok=True)
        ids = list(range(len(values)+1)) if ids is None else ids
        raw = struct.pack('<IIQ', len(values), len(values[0]), start)
        raw += struct.pack('<'+'i'*len(ids), *ids)
        raw += b''.join(struct.pack('<'+'f'*len(row), *row) for row in values)
        path.write_bytes(raw)
        return path

    def test_exact_with_different_file_chunking_and_aligned_positions(self):
        left = self.dump('a.bin', [[1, 2, 3, 4], [4, 3, 2, 1]], ids=[10, 11, 12])
        self.dump('b/first.bin', [[1, 2, 3, 4]], ids=[10, 11])
        self.dump('b/second.bin', [[4, 3, 2, 1]], ids=[11, 12], start=101)
        result = compare(left, self.root/'b', topk=2)
        self.assertTrue(result['full_byte_exact'])
        self.assertEqual(result['counts']['top1_equal_rows'], 2)
        self.assertEqual(result['mean_topk_overlap'], 1)
        self.assertEqual(result['rms_error'], 0)
        self.assertEqual(result['margins']['a']['mean'], 1)

    def test_drift_reports_magnitudes_rank_changes_and_location(self):
        a = self.dump('a.bin', [[1, 2, 3, 4], [4, 3, 2, 1]])
        b = self.dump('b.bin', [[1, 2, 3, 2], [4, 3, 2, 1]])
        result = compare(a, b, topk=2)
        self.assertFalse(result['full_byte_exact'])
        self.assertEqual(result['max_absolute_error'], 2)
        self.assertAlmostEqual(result['rms_error'], math.sqrt(4/8))
        self.assertEqual(result['max_absolute_error_at']['column'], 3)
        self.assertEqual(result['counts']['top1_equal_rows'], 1)
        self.assertEqual(result['counts']['bitwise_mismatches'], 1)

    def test_nan_and_infinity_counts_remain_valid_json(self):
        a = self.dump('a.bin', [[float('nan'), 2, float('inf'), -float('inf')]])
        b = self.dump('b.bin', [[float('nan'), 2, float('inf'), -float('inf')]])
        result = compare(a, b)
        self.assertTrue(result['comparison_byte_exact'])
        self.assertFalse(result['all_compared_values_finite'])
        self.assertEqual(result['counts']['nan_a'], 1)
        self.assertEqual(result['counts']['positive_inf_b'], 1)
        json.dumps(result, allow_nan=False)
        a = self.dump('a.bin', [[float('nan')]])
        b = self.dump('b.bin', [[float('nan')]])
        result = compare(a, b)
        self.assertIsNone(result['max_absolute_error'])
        self.assertIsNone(result['rms_error'])
        self.assertIsNone(result['margins']['a']['mean'])
        json.dumps(result, allow_nan=False)

    def test_refuses_bad_headers_teacher_ids_or_ambiguous_positions(self):
        a = self.dump('a.bin', [[1, 2]], ids=[1, 2])
        b = self.dump('b.bin', [[1, 2, 3]], ids=[1, 2])
        with self.assertRaisesRegex(ValueError, 'Vocabulary'):
            compare(a, b)
        b = self.dump('b.bin', [[1, 2]], ids=[1, 3])
        with self.assertRaisesRegex(ValueError, 'input/target IDs'):
            compare(a, b)
        b.write_bytes(b.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, 'file length'):
            compare(a, b)
        self.dump('overlap/first.bin', [[1, 2]])
        self.dump('overlap/second.bin', [[1, 2]])
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            compare(a, self.root/'overlap')

    def test_caps_and_unmatched_positions_cannot_claim_full_equality(self):
        a = self.dump('a.bin', [[1, 2], [3, 4]])
        b = self.dump('b.bin', [[1, 2], [3, 4]])
        result = compare(a, b, max_rows=1, max_vocab=1)
        self.assertTrue(result['comparison_byte_exact'])
        self.assertIsNone(result['full_byte_exact'])
        self.assertTrue(result['limits']['row_cap_reached'])
        b = self.dump('b.bin', [[3, 4]], ids=[1, 2], start=101)
        result = compare(a, b)
        self.assertEqual(result['counts']['unmatched_rows_a'], 1)
        self.assertIsNone(result['full_byte_exact'])


if __name__ == '__main__':
    unittest.main()
