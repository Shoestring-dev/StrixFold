"""CPU-only validation of the production query-QD fixture layout; never initializes HIP."""
import math
import unittest

from index_microbench import floats_bf16, make_inputs


class QueryQdInputsTest(unittest.TestCase):
    def test_query_qd_keeps_the_native_bf16_layout_and_is_reproducible(self):
        rows, n = 9, 73
        inputs = make_inputs(rows, n, query_qd=True)
        self.assertEqual(inputs, make_inputs(rows, n, query_qd=True))
        self.assertEqual(tuple(map(len, inputs)),
                         (rows*8192, n*64, n*4, rows*64, rows*8))
        self.assertNotEqual(inputs[0], make_inputs(rows, n, query_qd=False)[0])
        self.assertNotEqual(inputs[0][:8192], inputs[0][8192:16384])

    def test_each_query_block_has_e2m1_values_with_one_common_power_of_two_scale(self):
        q = floats_bf16(make_inputs(3, 17, query_qd=True)[0])
        magnitude = (0., .5, 1., 1.5, 2., 3., 4., 6.)
        domains = [{math.ldexp(m, exponent) for m in magnitude}
                   for exponent in (-5, -2, 0, 2, 5)]
        self.assertTrue(all(math.isfinite(x) for x in q))
        self.assertTrue(any(x < 0 for x in q))
        self.assertTrue(any(x > 0 for x in q))
        self.assertTrue(any(x == 0 for x in q))
        for first in range(0, len(q), 32):
            block = {abs(x) for x in q[first:first+32]}
            self.assertTrue(any(block <= domain for domain in domains))


if __name__ == '__main__':
    unittest.main()
