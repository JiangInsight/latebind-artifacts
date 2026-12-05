import importlib.util
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
SPEC = importlib.util.spec_from_file_location("locomo_f1_adapter", Path(__file__).resolve().parent / "locomo_f1_adapter.py")
adapter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adapter)


class NormalizationTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(adapter.normalize_exact("The Cat, and a DOG!"), "cat dog")
        self.assertEqual(adapter.normalize_exact("May 23, 2023"), "may 23 2023")
        self.assertEqual(adapter.normalize_exact("the and a an"), "")
        self.assertEqual(adapter.normalize_exact("  Theater   play  "), "theater play")
        self.assertEqual(adapter.normalize_exact("caf\u00e9\u2014x"), "caf\u00e9\u2014x")
        self.assertEqual(adapter.normalize_exact(""), "")

    def test_normalized_exact_match(self):
        self.assertEqual(adapter.normalized_exact_match("The answer.", "answer"), 1.0)
        self.assertEqual(adapter.normalized_exact_match("answers", "answer"), 0.0)
        self.assertEqual(adapter.normalized_exact_match("7 May, 2023", "7 may 2023"), 1.0)


class F1Tests(unittest.TestCase):
    def test_single_answer_categories(self):
        self.assertEqual(adapter.official_f1(2, "Paris", "paris"), 1.0)
        self.assertEqual(adapter.official_f1(4, "running dogs", "the dog runs"), 1.0)
        self.assertEqual(adapter.official_f1(4, "red apple", "red car"), 0.5)
        self.assertEqual(adapter.official_f1(4, "", "anything"), 0.0)
        self.assertEqual(adapter.official_f1(2, "blue", "green"), 0.0)

    def test_comma_list_scoring(self):
        self.assertAlmostEqual(adapter.official_f1(1, "red, green", "red, green, blue"), 2 / 3, places=12)
        self.assertEqual(adapter.official_f1(1, "blue, red, green, pink", "red, blue"), 1.0)
        self.assertAlmostEqual(adapter.official_f1(4, "red, green", "red, green, blue"), 0.8, places=12)
        self.assertEqual(adapter.official_f1(1, "green", "green"), 1.0)

    def test_open_domain_reference_splitting(self):
        self.assertEqual(adapter.official_f1(3, "Likely yes", "Likely yes; because she likes it"), 1.0)
        self.assertAlmostEqual(adapter.official_f1(4, "Likely yes", "Likely yes; because she likes it"), 0.5, places=12)
        self.assertEqual(adapter.official_f1(3, "because she enjoys it", "Likely yes; because she enjoys it"), 0.0)
        self.assertAlmostEqual(adapter.official_f1(4, "because she enjoys it", "Likely yes; because she enjoys it"), 0.8, places=12)

    def test_scope_validation(self):
        for category in (0, 5, "1", 1.0, True):
            with self.assertRaises(ValueError):
                adapter.official_f1(category, "a", "a")
        with self.assertRaises(ValueError):
            adapter.official_f1(1, None, "a")
        with self.assertRaises(ValueError):
            adapter.normalize_exact(3)


if __name__ == "__main__":
    unittest.main()
