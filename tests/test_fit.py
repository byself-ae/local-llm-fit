import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import llm_fit  # noqa: E402


def run(*args):
    buf = io.StringIO()
    with redirect_stdout(buf):
        llm_fit.main(list(args))
    return buf.getvalue()


class FitTests(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(llm_fit.budget_gb(48), 36)
        self.assertEqual(llm_fit.budget_gb(256), 192)
        self.assertEqual(llm_fit.budget_gb(16), 8)
        self.assertEqual(llm_fit.budget_gb(8), 4)
        self.assertEqual(llm_fit.budget_gb(0), 0)

    def test_apple_bandwidth(self):
        self.assertEqual(llm_fit.apple_bandwidth("Apple M5 Pro"), 273)
        self.assertEqual(llm_fit.apple_bandwidth("Apple M2"), 100)
        self.assertEqual(llm_fit.apple_bandwidth("Intel Core i7"), 0)

    def test_estimates_near_our_measurements(self):
        by = {(m.name, m.quant): m for m in llm_fit.MODELS}
        q4 = by[("Qwen 4 35B-A3B", "4-bit (Q4_K_M)")]
        q38 = by[("Qwen3.8 27B", "5-bit (Q5_K_M)")]
        # measured 42-44 and 9-10 tokens/s on an M5 Pro (273 GB/s)
        self.assertTrue(43 * 0.7 <= llm_fit.tokens_per_second(q4, 273) <= 43 * 1.3)
        self.assertTrue(9.5 * 0.7 <= llm_fit.tokens_per_second(q38, 273) <= 9.5 * 1.3)

    def test_what_if_48gb_mac(self):
        r = json.loads(run("--chip", "Apple M5 Pro", "--memory", "48", "--json"))
        self.assertEqual(r["best"]["model"], "Qwen 4 35B-A3B")
        fits = {(x["model"], x["quant"]) for x in r["models"] if x["fits"]}
        self.assertNotIn(("gpt-oss 120B", "MXFP4"), fits)

    def test_small_machine_gets_smallest(self):
        r = json.loads(run("--memory", "8", "--chip", "Apple M1", "--json"))
        self.assertEqual(r["best"]["model"], "Qwen3.5 4B")

    def test_no_bandwidth_no_speed(self):
        r = json.loads(run("--memory", "64", "--chip", "Intel Core i9", "--json"))
        self.assertTrue(all(x["est_tokens_per_second"] is None for x in r["models"]))

    def test_text_output(self):
        out = run("--chip", "Apple M4 Max", "--memory", "128", "--all")
        self.assertIn("Our pick: gpt-oss 120B", out)
        self.assertIn("too big", out)

    def test_models_sorted_biggest_first(self):
        sizes = [m.file_gb for m in llm_fit.MODELS]
        self.assertEqual(sizes, sorted(sizes, reverse=True))


if __name__ == "__main__":
    unittest.main()
