"""Reference construction fixtures. No files, models, services or legacy imports."""

import unittest

from training.mmprolong_grpo.structure.answers import build_reference, parse_list


def row(question, answer, fmt="List"):
    return {
        "id": "test",
        "question": question,
        "answer": answer,
        "answer_format": fmt,
        "kind": "single",
        "answerable": True,
        "evidence_pages": [0],
        "related_context_pages": [],
    }


class SourceListTests(unittest.TestCase):
    def test_preserve_boundaries_and_lexemes(self):
        raw = r"""["Dec 22, 2017", "quoted \"word\"", "01", 9, -0.00, 3E-012, 9]"""
        self.assertEqual(
            parse_list(raw), ["Dec 22, 2017", 'quoted "word"', "01", "9", "-0.00", "3E-012", "9"]
        )
        self.assertEqual(
            parse_list(r"""['Bob\'s', "A, B", '\u03bb', +0.10, .5,]"""),
            ["Bob's", "A, B", "λ", "+0.10", ".5"],
        )

    def test_malformed_values_are_reviewed(self):
        for raw in (
            "",
            "foo",
            "{}",
            "[]",
            "[[]]",
            r'[""]',
            "[' ']",
            "['x', True]",
            "[true]",
            "[null]",
            "[NaN]",
            "[-Infinity]",
            "[01]",
            "[(1, 2)]",
            "[1-2]",
            "['x' 'y']",
            "[1] + [2]",
            "['x', #comment\n 'y']",
            "[x for x in range(2)]",
            "[open('test')]",
            "[b'x']",
            r"""['\q']""",
            r'["\ud800"]',
            r'["\u0000"]',
            r'["\u003c|im_end|>"]',
            "[" * 1500 + "]" * 1500,
            "[" + "9," * 257 + "1]",
            " " * 8193 + "[1]",
        ):
            with self.subTest(raw=raw[:50]), self.assertRaises(ValueError):
                parse_list(raw)


class ReferenceTests(unittest.TestCase):
    def test_explicit_roles_preserve_duplicates_and_units(self):
        cases = [
            (
                "According to Table 4 on Page 16, what are the totals for Cues, Warnings, and Messages, respectively?",
                "[13, 10, 10]",
                ["Cues", "Warnings", "Messages"],
            ),
            (
                "On Page 12, what are the S4 (Rapid control) strategy thresholds for T01, T12, T21, and T10, in that order?",
                "[300, 450, 350, 200]",
                ["T01", "T12", "T21", "T10"],
            ),
            (
                "What are IBMPV's relative errors for market potential and sales, respectively, in 2023-Q4?",
                "['111.58%', '18.83%']",
                ["market potential", "sales"],
            ),
            (
                "What are the received, accepted, and published dates, in that order?",
                "['December 22, 2017', 'June 25, 2018', 'August 9, 2018']",
                ["received", "accepted", "published"],
            ),
        ]
        for q, raw, roles in cases:
            with self.subTest(question=q):
                audit = {}
                ref = build_reference(row(q, raw), audit=audit)
                self.assertEqual((ref["relation"], ref["binding"]), ("fields", "position"))
                self.assertEqual([v["display"] for v in ref["items"]], parse_list(raw))
                self.assertEqual([v["role"] for v in ref["items"]], roles)
                a, b = audit["span"]
                self.assertEqual(q[a:b], audit["trigger"])
                self.assertEqual(audit["rule_id"], "explicit_roles")

    def test_distinct_requests(self):
        q = "What percentage passed, and how many failed?"
        ref = build_reference(row(q, "['20%', 3]"))
        self.assertEqual(ref["relation"], "fields")
        self.assertEqual([v["unit"] for v in ref["items"]], ["percent", "count"])

    def test_collection_and_order(self):
        ref = build_reference(
            row(
                "Which two parameters are listed under “Outlier Removal” in Table 6?",
                "['threshold_x','threshold_y']",
            )
        )
        self.assertEqual(ref["relation"], "unordered")
        self.assertEqual([v["type"] for v in ref["items"]], ["identifier", "identifier"])
        ref = build_reference(
            row(
                "What is the ranking of the prediction tools based on ACCg, from highest to lowest?",
                "['Grit', 'Pscan', 'FIMO', 'Swan', 'PWMScan', 'Clover']",
            )
        )
        self.assertEqual(ref["relation"], "ordered")
        self.assertEqual(
            build_reference(row("What sequence lengths were tested?", "[2,4]"))["relation"], "unordered"
        )

    def test_explicit_order_and_ambiguous_source_groups(self):
        for cue in (
            "in panel order",
            "in ranked order",
            "in table order",
            "in the order conducted",
            "ordered from outermost to innermost",
            "in their listed order",
            "in decreasing order",
        ):
            with self.subTest(cue=cue):
                ref = build_reference(
                    row(f"Which two tests were included, {cue}?", "['Test X','Test Y']")
                )
                self.assertEqual(ref["relation"], "ordered")
        for source in (
            row("Report (i) the mean, and (ii) the class under which it is listed.", "[1,'abc']"),
            row("What are the titles of Figures 1–3?", "['X','Y','Z']"),
            row("Which site IDs were reported?", "[12,13]"),
            row("Which genotypes occurred?", "['80M','SM80']"),
            row("Which two expressions?", r"['\\lambda', 'n ∈ R']"),
            row("What keywords are listed?", "long context, models, training", "String"),
            row(
                "Which gene increased expression, and by how much?",
                "Gene Z increased 30 fold.",
                "String",
            ),
            row("What is the bound?", r"\(\Omega(r^2)\)", "String"),
        ):
            with self.subTest(source=source), self.assertRaises(ValueError):
                build_reference(source)

    def test_reference_safety(self):
        for question, raw in [
            ("Which two tools?", "['one']"),
            ("Which two tools?", "['one','two','three']"),
            ("Which two tools?", "['one','ONE']"),
            ("Which two thresholds?", "[1,1.0]"),
            ("What are the values, respectively?", "[28,30]"),
            ("What are the counts for X, Y and Z respectively?", "[28,30]"),
            ("What are the counts for X and X respectively?", "[28,30]"),
            ("What are the counts for X and Y?", "['X: 5','Y: 7']"),
            ("Which two tools and what model were chosen?", "['A','B','C']"),
            ("What are the tied rankings from highest to lowest?", "['A','B']"),
            ("How many entries are listed?", "[1,2]"),
            ("Outline the result.", "['a','b']"),
            ("What are the values?", "[" + ",".join(map(str, range(9))) + "]"),
        ]:
            with self.subTest(question=question), self.assertRaises(ValueError):
                build_reference(row(question, raw))

    def test_single_values(self):
        cases = [
            ("What minimum CMake version is required?", "3.16", "String", "identifier"),
            ("What source or reference is listed?", "[49]", "String", "identifier"),
            (
                "By how many percentage points did Sweden’s rate exceed the other rate?",
                "83.8",
                "Float",
                "quantity",
            ),
            ("How much did it decrease, in erg s^-1 cm^-2 Å^-1?", "3e-12", "Float", "quantity"),
        ]
        for question, value, fmt, kind in cases:
            ref = build_reference(row(question, value, fmt))
            self.assertEqual(ref["schema"], "mmprolong.reference.v3")
            self.assertEqual((ref["shape"], ref["relation"]), ("scalar", "single"))
            self.assertEqual(ref["items"][0]["type"], kind)
        with self.assertRaises(ValueError):
            build_reference(
                row("What symbol denotes the category, and what is its value?", "c(i); Sci-Fi", "String")
            )

    def test_only_native_unanswerable(self):
        source = {
            **row("What dropout rate?", "Not answerable.", "Unanswerable"),
            "answerable": False,
            "kind": "unanswerable",
            "evidence_pages": [],
            "related_context_pages": [5],
        }
        ref = build_reference(source)
        self.assertEqual((ref["relation"], ref["items"]), ("unanswerable", []))
        for change in (
            {"answerable": "False"},
            {"answerable": 0},
            {"answerable": True},
            {"kind": "single"},
            {"answer_format": "String"},
            {"answer": "unknown"},
            {"related_context_pages": []},
            {"related_context_pages": [True]},
            {"related_context_pages": [0, 0]},
            {"evidence_pages": [3]},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_reference({**source, **change})


if __name__ == "__main__":
    unittest.main()
