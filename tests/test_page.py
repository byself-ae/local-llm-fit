import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_page  # noqa: E402


class PageTests(unittest.TestCase):
    def test_page_has_the_same_numbers_as_the_command(self):
        self.assertEqual(build_page.page_data(), build_page.data(),
                         "run: python build_page.py")


if __name__ == "__main__":
    unittest.main()
