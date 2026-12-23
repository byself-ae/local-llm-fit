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

    def test_memory_is_weights_plus_conversation(self):
        r = json.loads(run("--chip", "Apple M5 Pro", "--memory", "48", "--json"))
        for x in r["models"]:
            self.assertAlmostEqual(x["needs_gb"],
                                   x["weights_gb"] + x["conversation_gb"], delta=0.11)
        by = {(x["model"], x["quant"]): x for x in r["models"]}
        self.assertEqual(by[("Qwen3.5 4B", "4-bit (Q4_K_M)")]["context"], 8192)
        self.assertEqual(by[("gpt-oss 20B", "MXFP4")]["context"], 32768)

    def test_bigger_context_needs_more_memory(self):
        usual = json.loads(run("--chip", "Apple M5 Pro", "--memory", "48", "--json"))
        big = json.loads(run("--chip", "Apple M5 Pro", "--memory", "48",
                             "--context", "128k", "--json"))
        self.assertEqual(big["context"], 131072)
        for a, b in zip(usual["models"], big["models"]):
            self.assertEqual(a["weights_gb"], b["weights_gb"])
            self.assertGreater(b["conversation_gb"], a["conversation_gb"])
            self.assertEqual(b["context"], 131072)
        # The 8-bit Qwen3.8 27B fits at its usual 32k and no longer at 128k.
        key = ("Qwen3.8 27B", "8-bit (Q8_0)")
        fit = lambda r: {(x["model"], x["quant"]): x["fits"] for x in r["models"]}
        self.assertTrue(fit(usual)[key])
        self.assertFalse(fit(big)[key])

    def test_conversation_memory_comes_from_the_design(self):
        by = {(m.name, m.quant): m for m in llm_fit.MODELS}
        m = by[("Mistral Medium 3.5 128B", "4-bit (Q4_K_M)")]
        # 88 layers x (keys + values) x 8 heads x 128 x 2 bytes, per token
        self.assertEqual(m.design.kv_bytes, 360448)
        self.assertAlmostEqual(llm_fit.seat_gb(m, 32768), 360448 * 32768 / 1e9)
        g = by[("Gemma 4 31B", "4-bit QAT (Q4_0)")]
        grow = llm_fit.seat_gb(g, 65536) - llm_fit.seat_gb(g, 32768)
        self.assertAlmostEqual(grow, g.design.kv_bytes * 32768 / 1e9)
        self.assertAlmostEqual(llm_fit.seat_gb(g, 32768) - grow, g.design.fixed_gb)

    def test_no_model_gets_more_context_than_it_supports(self):
        r = json.loads(run("--chip", "Apple M3 Ultra", "--memory", "512",
                           "--context", "1048576", "--json"))
        for x in r["models"]:
            self.assertLessEqual(x["context"], x["model_max_context"])
            self.assertLessEqual(x["max_context_limit"], x["model_max_context"])
        by = {(x["model"], x["quant"]): x for x in r["models"]}
        self.assertEqual(by[("gpt-oss 20B", "MXFP4")]["context"], 131072)
        out = run("--chip", "Apple M3 Ultra", "--memory", "512")
        self.assertIn("128k (the most the model supports)", out)

    def test_close_to_what_we_measured(self):
        # Measured on a 48 GB M5 Pro at a 32k context: Qwen 4 35B 4-bit about
        # 25.7 GB in use, Qwen3.8 27B 5-bit about 22 to 23 GB.
        by = {(m.name, m.quant): m for m in llm_fit.MODELS}
        q4 = llm_fit.load_gb(by[("Qwen 4 35B-A3B", "4-bit (Q4_K_M)")])
        q38 = llm_fit.load_gb(by[("Qwen3.8 27B", "5-bit (Q5_K_M)")])
        self.assertTrue(25.7 <= q4 <= 25.7 * 1.12)
        self.assertTrue(22.5 <= q38 <= 22.5 * 1.12)

    def test_context_argument(self):
        self.assertEqual(llm_fit._context_arg("64k"), 65536)
        self.assertEqual(llm_fit._context_arg("32768"), 32768)
        with self.assertRaises(Exception):
            llm_fit._context_arg("lots")

    def test_text_output_shows_context_and_quant(self):
        out = run("--chip", "Apple M5 Pro", "--memory", "48")
        self.assertIn("Qwen 4 35B-A3B 4-bit (Q4_K_M)", out)
        self.assertIn("GB at  32k", out)
        self.assertIn("GB at   8k", out)

    def test_safe_and_limit(self):
        self.assertEqual(llm_fit.limit_gb(48), 44)
        self.assertEqual(llm_fit.limit_gb(16), 12)
        self.assertEqual(llm_fit.limit_gb(8), 5)
        self.assertEqual(llm_fit.limit_gb(0), 0)
        for gb in (2, 4, 6, 8, 16, 24, 32, 64, 128, 512):
            self.assertGreaterEqual(llm_fit.limit_gb(gb), llm_fit.budget_gb(gb))
        r = json.loads(run("--chip", "Apple M5 Pro", "--memory", "48", "--json"))
        self.assertEqual((r["budget_gb"], r["limit_gb"]), (36, 44))
        for x in r["models"]:
            if x["fits"]:
                self.assertTrue(x["fits_at_limit"])
            self.assertGreaterEqual(x["max_context_limit"], x["max_context_safe"])
            # A model fits exactly when its context fits.
            self.assertEqual(x["fits"], x["max_context_safe"] >= x["context"])
            self.assertEqual(x["fits_at_limit"], x["max_context_limit"] >= x["context"])
        by = {(x["model"], x["quant"]): x for x in r["models"]}
        q8 = by[("Qwen3.8 27B", "8-bit (Q8_0)")]
        self.assertLess(q8["max_context_safe"], q8["max_context_limit"])
        self.assertLess(q8["max_context_limit"], q8["model_max_context"])

    def test_at_limit_rows_are_marked(self):
        out = run("--chip", "Apple M4", "--memory", "24")
        self.assertIn("at limit ", out)
        self.assertIn("16 GB safe", out)
        self.assertIn("20 GB at the limit", out)

    def test_what_if_card(self):
        key = ("Gemma 4 31B", "4-bit QAT (Q4_0)")

        def card(*more):
            r = json.loads(run("--chip", "Intel Core i9", "--memory", "32",
                               "--card", "24", "--json", *more))
            return {(x["model"], x["quant"]): x for x in r["models"]}[key]
        # On a 24 GB card: safe at 16k, only at the limit at 32k, not at 64k.
        small, usual, big = card("--context", "16k"), card(), card("--context", "64k")
        self.assertTrue(small["fits_graphics_card"])
        self.assertFalse(usual["fits_graphics_card"])
        self.assertTrue(usual["fits_graphics_card_at_limit"])
        self.assertFalse(big["fits_graphics_card_at_limit"])
        self.assertLess(usual["card_max_context_safe"], 32768)
        self.assertGreaterEqual(usual["card_max_context_limit"], 32768)

    def test_models_sorted_biggest_first(self):
        sizes = [m.file_gb for m in llm_fit.MODELS]
        self.assertEqual(sizes, sorted(sizes, reverse=True))


if __name__ == "__main__":
    unittest.main()
