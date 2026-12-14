"""The visible report tests (run with `python3 -m unittest discover`)."""

import unittest

from report import invoice_lines, invoice_total

ITEMS = [("bolt", 2, 125), ("nut", 1, 5), ("washer", 4, 250)]


class ReportTest(unittest.TestCase):
    def test_every_item_has_a_line(self):
        self.assertEqual(len(invoice_lines(ITEMS)), 3)

    def test_total(self):
        self.assertEqual(invoice_total(ITEMS), 1255)


if __name__ == "__main__":
    unittest.main()
