"""CPU-only checks for the isolated expanded scalar reward and BM25 selection."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from .prepare_quantity import distractor
from .quantity_reward import equivalent, quantity_reward, solution
from .train import arguments


def response(value):
    return json.dumps({"analysis": "working", "status": "answerable", "answer": value})


class QuantityTest(unittest.TestCase):
    def test_currency_and_scales(self):
        checks = [
            ("$31,477,000", "$31.477 million"),
            ("-1653000000 EUR", "-€1,653m"),
            ("($315)", "-$315"),
            ("-10078516", "(10,078,516)"),
            ("1,280,000,000 SEK", "1,280 SEK M"),
            ("403000 EUR", "403 kEUR"),
            ("5901000", "$5901(000)"),
            ("-28500 million yen", "(28.5) Billion JPY"),
            ("38 billion USD", "Approximately 38 USD bn"),
            ("$3.9365", "393.65 cents"),
            ("£1.1771", "117.71p"),
            ("12,627,000,000 ISK", "12,627 millions of krónur"),
            ("7.6 billion", "$7.6 billion"),
            ("$7,600,000,000", "$7.6 billion"),
            ("1,800,000 JPY", "1,800 thous. yen."),
            ("36 million USD", "36 million US dollars."),
        ]
        for answer, gold in checks:
            with self.subTest(answer=answer, gold=gold):
                self.assertTrue(equivalent(answer, gold))

    def test_units(self):
        for answer, gold in [
            ("1705 seconds", "28 minutes and 25 seconds"),
            ("48 months", "4 years"),
            ("145 mm", "145 mm (5.71 in)"),
            ("5.71 in", "145 mm (5.71 in)"),
            ("1.9 percentage points", "190 basis points"),
            ("700 bps", "7 percentage points increase"),
            ("200 mg/Nm³", "200 mg/NmÂ³"),
            ("71000000 m³", "71 Mm3"),
            ("520cm", "5.2m"),
            ("100 seconds", "100s"),
            ("8,400,000 bales", "8.4 million bales"),
        ]:
            with self.subTest(answer=answer, gold=gold):
                self.assertTrue(equivalent(answer, gold))

    def test_reject(self):
        for answer, gold in [
            ("36", "36 million US dollars."),
            ("$36", "36 million US dollars."),
            ("5 years", "5 days"),
            ("7%", "7 percentage points increase"),
            ("7 bps", "7 percentage points increase"),
            ("−$315", "$315"),
            ("€10", "$10"),
            ("31M", "31m"),
            ("37 billion JPY", "(37) billion JPY"),
            ("7.6 million", "$7.6 billion"),
            ("145 mm (10 in)", "145 mm (5.71 in)"),
            ("1,65 EUR", "165 EUR"),
            ("44 mg/Nm³", "44 mg/m3"),
            ("16 Mb", "16Mbytes"),
            ("16 MB/s", "16Mbytes"),
            ("0.5 hours", "0.50 seconds"),
            ("6.0", "6.01 hours"),
            ("$81 and $75", "$81"),
            ("about 1 or 2", "2 years"),
            ("NaN", "4 years"),
        ]:
            with self.subTest(answer=answer, gold=gold):
                self.assertFalse(equivalent(answer, gold))

    def test_questions(self):
        self.assertTrue(equivalent("870", "870€m", "OpCF value in euros (millions)?"))
        self.assertTrue(equivalent("-1653", "-€1,653m", "FX impact (in €m)?"))
        self.assertTrue(equivalent("38", "Approximately 38 USD bn", "Value in USD bn?"))
        self.assertFalse(
            equivalent(
                "38",
                "Approximately 38 USD bn",
                "Assets were 2 billion. What is the revenue?",
            )
        )
        self.assertTrue(
            equivalent(
                "7", "7 percentage points increase", "By how many percentage points?"
            )
        )
        self.assertFalse(
            equivalent("7", "7 percentage points increase", "Change in percent?")
        )
        self.assertTrue(equivalent("0.5", "0.50 seconds", "Difference (in seconds)?"))
        self.assertFalse(equivalent("0.5", "0.50 seconds", "Difference (in minutes)?"))

    def test_schema(self):
        ref = solution("Revenue?", "$7.6 billion")
        self.assertEqual(
            quantity_reward("<think>\n\n</think>\n\n" + response("$7600 million"), ref),
            1.0,
        )
        self.assertEqual(quantity_reward(response("7600"), ref), 0.0)
        for bad in [
            response(["7.6"]),
            response(7.6),
            response("$7.6 billion") + " other",
            response("7")[:-1] + ',"answer":"$7.6 billion"}',
            "{}",
            "",
        ]:
            self.assertEqual(quantity_reward(bad, ref), -0.1)
        self.assertEqual(
            quantity_reward(
                '{"analysis":"x","status":"insufficient","missing":["x"]}', ref
            ),
            0.0,
        )
        self.assertEqual(quantity_reward(response("15"), solution("x", "15%")), 0.0)

    def test_training_flags(self):
        for mode in ("full", "full_llm", "lora", "p3"):
            flags = arguments(
                mode, 3, Path("out"), fixed_data=Path("data"), quantity_bm25=True
            )
            for k, v in (
                ("reward_funcs", "docscope_quantity_v2"),
                ("max_length", "9216"),
                ("vllm_max_model_len", "10240"),
                ("max_completion_length", "1024"),
                ("dynamic_sample", "false"),
                ("dataset_shuffle", "false"),
            ):
                self.assertEqual(flags[flags.index("--" + k) + 1], v)
        self.assertIn("docscope_numeric", arguments("full", 3, Path("out")))

    def test_distractor(self):
        doc = SimpleNamespace(
            pages=range(5),
            texts=["gold", "text", " ", "ok", "x"],
            search=lambda q, k: [{"page": i, "score": 4 - i} for i in range(5)],
        )
        render = lambda pages: (
            (None, "images") if 1 in pages else ({"pages": pages}, 8000)
        )
        chosen, skip = distractor(doc, "query", {0}, render)
        self.assertEqual(chosen, ({"pages": {0, 3}}, 8000, 3, 4, 1))
        self.assertEqual(skip, {"gold": 1, "images": 1, "no_match": 1})
        self.assertIsNone(distractor(doc, "query", {0, 3}, render)[0])
