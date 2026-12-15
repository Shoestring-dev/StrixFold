"""The visible tests for pager.py (run with `python3 -m unittest discover`)."""

import unittest

from pager import page_count, page_items


class PagerTest(unittest.TestCase):
    def test_first_page(self):
        self.assertEqual(page_items(list(range(10)), 1, 3), [0, 1, 2])

    def test_second_page(self):
        self.assertEqual(page_items(list(range(10)), 2, 3), [3, 4, 5])

    def test_page_count(self):
        self.assertEqual(page_count(10, 3), 4)


if __name__ == "__main__":
    unittest.main()
