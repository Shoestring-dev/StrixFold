"""The visible money tests (run with `python3 -m unittest discover`)."""

import unittest

from money import format_cents


class MoneyTest(unittest.TestCase):
    def test_two_decimals(self):
        self.assertEqual(format_cents(5), "$0.05")
        self.assertEqual(format_cents(1205), "$12.05")


if __name__ == "__main__":
    unittest.main()
