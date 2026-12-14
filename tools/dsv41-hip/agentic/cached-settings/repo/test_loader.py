"""The visible loader tests (run with `python3 -m unittest discover`)."""

import os
import tempfile
import unittest

from loader import load_settings, reset_cache

SAMPLE = "# sample settings\nname=demo\nfeatures=fast, small\n"


class LoaderTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "app.conf")
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write(SAMPLE)
        reset_cache()

    def test_values_are_lists(self):
        settings = load_settings(self.path)
        self.assertEqual(settings["name"], ["demo"])
        self.assertEqual(settings["features"], ["fast", "small"])

    def test_mutating_a_result_does_not_change_the_cache(self):
        first = load_settings(self.path)
        first["features"].append("extra")
        second = load_settings(self.path)
        self.assertEqual(second["features"], ["fast", "small"])


if __name__ == "__main__":
    unittest.main()
