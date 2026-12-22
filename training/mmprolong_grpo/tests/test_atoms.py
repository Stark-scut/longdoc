"""CPU-only acceptance tests for the MMProLong v3 atomic rules."""

import unittest

from training.mmprolong_grpo.reward_v3.atoms import (
    infer_atom,
    match_atom,
    validate_atom,
)


class AtomicTests(unittest.TestCase):
    def ref(self, display, question="What was the value?", **kwargs):
        item = infer_atom(display, question, **kwargs)
        validate_atom(item)
        self.assertIs(match_atom(item, display), True)
        return item

    def check(self, item, yes=(), no=()):
        for prediction in yes:
            with self.subTest(item=item, prediction=prediction):
                self.assertIs(match_atom(item, prediction), True)
        for prediction in no:
            with self.subTest(item=item, prediction=prediction):
                self.assertIs(match_atom(item, prediction), False)

    def test_target_unit_not_conditions(self):
        # 36632 and 14355
        item = self.ref(
            "1250.1", "By how many kPa does strength with 1% EPS exceed stress at 25%?", numeric=True
        )
        self.assertEqual(item["unit"], "kPa")
        self.check(item, ["1,250.10 kPa", "1.2501 MPa"], ["1250.1%", "1250.1 Pa"])
        count = self.ref("52", "How many tasks succeed if a 65.00% rate is applied?", numeric=True)
        self.assertEqual(count["unit"], "count")
        self.check(count, ["52.0"], ["52%", "52.00001", "52 or 53", "52 tasks"])

    def test_percent_and_percentage_points(self):
        # 68199 and 69598
        points = self.ref("83.8", "By how many percentage points did Sweden's rate exceed the other rate?")
        self.assertEqual(points["unit"], "percentage_point")
        self.assertTrue(points["allow_bare"])
        self.check(points, ["83.8 percentage points", "83.8 pp"], ["83.8%", "0.838", "8380 bp"])
        rate = self.ref("111.58%", "What are the relative errors?", role="market potential")
        self.assertFalse(rate["allow_bare"])
        self.assertEqual(rate["role"], "market potential")
        self.check(rate, ["111.580 percent"], ["111.58", "1.1158", "111.58 pp"])
        requested = self.ref("79.09", "What percentage of participants responded?")
        self.check(requested, ["79.09%"], ["0.7909", "0.7909%"])
        with self.assertRaisesRegex(ValueError, "unit_conflict"):
            infer_atom("1.5%", "How many percentage points did the rate fall?")

    def test_scientific_notation(self):
        # 31542 and 48956
        flux = self.ref("3e-12", "By how much did flux density decrease, in erg s^-1 cm^-2 Å^-1?")
        self.assertEqual(flux["unit"], "erg s^-1 cm^-2 Å^-1")
        self.check(flux, ["0.000000000003", "3 × 10⁻¹²", "3E−12 erg s⁻¹ cm⁻² Å⁻¹"], ["0", "3e12", "3e-12 Å"])
        expansion = self.ref("6.16 × 10⁻⁶ °C⁻¹")
        self.check(expansion, ["0.00000616 °C^-1"], ["6.16e-6", "6.16e-6 °C", "6.16e6 °C⁻¹"])
        self.check(self.ref("1.3e+17"), ["130000000000000000"], ["130000000000000001"])
        self.check(self.ref("10⁻⁶"), ["0.000001"], ["1e-5"])

    def test_units_and_currency(self):
        self.check(self.ref("2 m"), ["200 cm", "0.002 km"], ["2 M", "2", "2 m/s"])
        self.check(self.ref("1 min"), ["60 s", "60000 ms"], ["60", "60 m"])
        self.check(
            self.ref("$1.2 million"), ["USD 1200000", "1,200,000 USD"], ["€1200000", "1.2 million", "$1.2"]
        )
        self.check(self.ref("84.83°C"), ["84.83 degrees Celsius"], ["84.83 K", "84.83"])
        self.check(self.ref("3 MB"), ["3.0 MB"], ["3 Mb", "3 mb"])
        self.check(self.ref("1 μM"), ["1 µM"], ["1 μm", "1 mM"])

    def test_precision(self):
        ref = self.ref("75.93", "What percentage was identified? Round the result to two decimal places.")
        self.assertEqual(ref["precision"], "decimal_places")
        self.assertEqual(ref["places"], 2)
        self.check(ref, ["75.930%"], ["75.934%", "76"])
        fixed = self.ref("1.20", "Use exactly two decimal places.")
        self.check(fixed, ["1.20"], ["1.2", "1.200", "1.20e0"])
        self.assertEqual(
            self.ref("0.6", "How much higher than the rounded upper factor?")["precision"], "exact"
        )
        with self.assertRaisesRegex(ValueError, "unrounded_reference"):
            infer_atom("1.256", "Round to 2 decimal places.")

    def test_invalid_and_bounded_numeric_values(self):
        ref = self.ref("1234")
        for malformed in (
            "NaN",
            "Inf",
            "1,23,4",
            "1 234",
            "1,234±0",
            "1234 unknown",
            "1234 1234",
            "1234e301",
            "1234e-301",
            "1" * 101,
            "1" * 512,
            "1.2.34",
            "1234 mg/unknown",
        ):
            with self.subTest(malformed=malformed):
                self.assertIs(match_atom(ref, malformed), False)
                with self.assertRaises(ValueError):
                    infer_atom(malformed, "What is the value?", numeric=True)
        self.check(ref, ["1,234", "1.234e3", "+1234"], ["1234 + 0", "1234.0000000000001"])

    def test_fraction_opt_in(self):
        self.check(self.ref("0.5"), [], ["1/2"])
        self.check(self.ref("0.5", "What fraction was tested?"), ["1/2", "2 / 4"], ["1/0", "2/4 or 1/2"])

    def test_version_reference_and_literals(self):
        for display, question, wrong in (
            ("3.16", "What minimum CMake version is required?", "3.160"),
            ("[49]", "What source or reference is listed?", "49"),
            ("threshold_x", "Which two parameters?", "threshold_X"),
            ("0012", "Which series?", "12"),
            ("c(i)", "Which symbol?", "c(j)"),
        ):
            ref = self.ref(display, question)
            self.assertIn(ref["type"], ("identifier", "literal"))
            self.check(ref, [f"  {display}  "], [wrong])

    def test_date_granularity(self):
        publication = self.ref("December 22, 2017", "What are the received and published dates?")
        self.assertEqual(publication["granularity"], "day")
        self.check(
            publication, ["2017-12-22", "22 Dec 2017"], ["2017-12", "2017", "2017-12-32", "12/22/2017"]
        )
        year = self.ref("2024", "What year was the study published?", numeric=True)
        self.check(year, [], ["2024.0", "2024-01-01"])
        month = self.ref("April 2024")
        self.check(month, ["2024-04"], ["2024-04-01"])
        for invalid in ("02/03/2020", "February 29, 2023"):
            with self.assertRaises(ValueError):
                infer_atom(invalid, "What date?")

    def test_interval(self):
        ref = self.ref("[1, 3) kg", "What is the range?")
        self.check(ref, ["[1.0,3.00) kg"], ["[1,3] kg", "1–3 kg", "[3,1) kg", "[1,3)", "[1,3) g"])
        self.check(self.ref("-1–4", "What is the interval?"), ["-1 to 4"], ["1–4", "-1", "-1–3"])

    def test_boolean_and_text(self):
        self.check(self.ref("No", "Did the test pass?"), ["no", "FALSE"], ["Yes", "No, probably"])
        ref = self.ref("Science Fiction & Fantasy", "Which category?")
        ref["aliases"] = ["SF & Fan"]
        validate_atom(ref)
        self.check(ref, ["SF & Fan", "Science  Fiction & Fantasy"])
        self.assertIsNone(match_atom(ref, "fantasy"))
        self.assertIs(match_atom(ref, ""), False)

    def test_inconsistent_ref(self):
        item = self.ref("3.2 mg")
        for changes in (
            {"unit": "kg"},
            {"value": "3.1"},
            {"value": "NaN"},
            {"aliases": ["3.2 kg"]},
            {"unit": []},
            {"precision": "approx"},
            {"allow_bare": 1},
            {"type": "unknown"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_atom({**item, **changes})


if __name__ == "__main__":
    unittest.main()
