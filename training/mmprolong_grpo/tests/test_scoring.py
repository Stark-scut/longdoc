"""End-to-end checks of typed v5c scores."""

import json
import unittest
from tempfile import TemporaryDirectory

from training.mmprolong_grpo.reward_v3.judge import Judge
from training.mmprolong_grpo.reward_v3.scoring import (
    EMPTY_THINK,
    _best,
    reference_completion,
    score,
    validate_reference,
)
from training.mmprolong_grpo.structure.answers import build_reference


def example(q, raw, fmt="List"):
    return build_reference(
        {
            "question": q,
            "answer": raw,
            "answer_format": fmt,
            "kind": "single",
            "answerable": True,
            "id": "fixture",
        }
    )


def answer(v):
    return json.dumps({"analysis": "checked", "status": "answerable", "answer": v})


COUNT = example("How many rows?", "3", "Integer")
FIELDS = example(
    "What are the totals for Cues, Warnings, and Messages, respectively?", "[13,10,10]"
)
U = build_reference(
    {
        "id": "u",
        "question": "Who?",
        "answer": "Not answerable.",
        "kind": "unanswerable",
        "answer_format": "Unanswerable",
        "answerable": False,
        "related_context_pages": [3],
        "evidence_pages": [],
    }
)
INSUFFICIENT = reference_completion(U)


def run_answer(ref, val, **kwargs):
    return score(answer(val), ref, finish_reason="stop", **kwargs)


class ScoringTests(unittest.TestCase):
    def test_v5c_strict(self):
        for raw in (
            answer(3),
            answer([3]),
            answer([None]),
            answer([]),
            answer([["3"]]),
            answer(" "),
            answer("\ud800"),
            answer("<|im_end|>"),
            answer("\u0000"),
            answer("3") + answer("3"),
            "prefix " + answer("3"),
            '{"answer":"3","status":"answerable","analysis":"ok"}',
            '{"analysis":"ok","status":"answerable","answer":"3","answer":"4"}',
            '{"analysis":"ok","status":"answerable","answer":"3","missing":[]}',
            '{"analysis":"ok","status":"insufficient","missing":[]}',
            '{"analysis":"ok","status":"answerable","answer":NaN}',
        ):
            with self.subTest(raw=raw):
                out = score(raw, COUNT, finish_reason="stop")
                self.assertEqual(
                    (out["route"], out["reward"], out["comparable"]),
                    ("format", -0.1, False),
                )
        self.assertEqual(
            score(EMPTY_THINK + answer("3"), COUNT, finish_reason="stop")["reward"], 1
        )
        self.assertEqual(
            score(answer("4").replace("checked", "3"), COUNT, finish_reason="stop")[
                "reward"
            ],
            0,
        )

    def test_metadata(self):
        for reason, flag, want in (
            ("stop", False, 1),
            ("length", True, -0.1),
            ("length", False, None),
            ("error", False, None),
            (None, False, None),
        ):
            rec = score(answer("3"), COUNT, finish_reason=reason, is_truncated=flag)
            self.assertEqual(rec["reward"], want)

    def test_recovery(self):
        self.assertEqual(run_answer(COUNT, '["3"]')["route"], "shape")
        rec = run_answer(COUNT, ["3"])
        self.assertEqual(
            (rec["reward"], rec["content_score"], rec["comparable"]), (0.9, 1, False)
        )
        self.assertEqual(run_answer(COUNT, ["3"], discount=0)["reward"], 1)
        self.assertEqual(run_answer(COUNT, ["4"])["reward"], 0)
        self.assertEqual(run_answer(COUNT, ["3", "4"])["reward"], 0)
        self.assertEqual(run_answer(COUNT, ["3"] * 33)["route"], "over_limit")
        self.assertEqual(run_answer(FIELDS, '["13","10","10"]')["route"], "shape")

    def test_fields(self):
        for values, want in (
            (["13", "10", "10"], 1),
            (["13", "10"], 0.8),
            (["13", "10", "9"], 2 / 3),
            (["Messages: 13", "Warnings: 10", "Cues: 10"], 0),
            (["Unknown: 13", "10", "10"], 0),
            (["Cues: 13", "Warnings: 10", "Messages: 10"], 1),
        ):
            self.assertEqual(run_answer(FIELDS, values)["reward"], want)
        labeled = {**FIELDS, "binding": "label"}
        self.assertEqual(
            run_answer(labeled, ["Warnings: 10", "Cues: 13"])["reward"], 0.8
        )
        self.assertEqual(
            run_answer(labeled, ["Cues: 13", "Cues: 13"])["route"], "binding"
        )
        self.assertEqual(run_answer(labeled, ["13", "10", "10"])["route"], "binding")
        self.assertEqual(
            run_answer({**FIELDS, "binding": "either"}, ["Cues: 13", "10"])["route"],
            "binding",
        )

    def test_percent_positions(self):
        ref = example(
            "What are the relative errors for market potential and sales, respectively?",
            "['111.58%','18.83%']",
        )
        for vs, s in (
            (["111.58%", "18.83%"], 1),
            (["111.58%"], 2 / 3),
            (["18.83%", "111.58%"], 0),
        ):
            self.assertEqual(run_answer(ref, vs)["reward"], s)
        ref = example(
            "By how many percentage points did the rate rise?", "83.8", "Float"
        )
        for val, s in (
            ("83.8", 1),
            ("83.8 percentage points", 1),
            ("83.8%", 0),
            (["83.8"], 0.9),
        ):
            self.assertEqual(run_answer(ref, val)["reward"], s)

    def test_unordered_matching(self):
        ref = example(
            "Which two parameters are listed?", "['threshold_x','threshold_y']"
        )
        for values, want in (
            (["threshold_y", "threshold_x"], 1),
            (["threshold_x"] * 2, 0.5),
            (["threshold_x", "threshold_y", "threshold_x"], 0.8),
            (["threshold_x, threshold_y"], 0),
        ):
            self.assertEqual(run_answer(ref, values)["reward"], want)
        self.assertEqual(
            _best({0: {0: "rule", 1: "judge"}, 1: {0: "judge"}}),
            ((0, 1, "judge"), (1, 0, "judge")),
        )
        self.assertEqual(
            _best({0: {0: "judge", 1: "rule"}, 1: {0: "rule", 1: "judge"}}),
            ((0, 1, "rule"), (1, 0, "rule")),
        )

    def test_order_and_complete_literals(self):
        vs = ["Grit", "Pscan", "FIMO", "Swan", "PWMScan", "Clover"]
        ref = example(
            "What is the ranking of the tools from highest to lowest?", json.dumps(vs)
        )
        self.assertEqual(run_answer(ref, [vs[1], vs[0], *vs[2:]])["reward"], 4 / 6)
        ref = example(
            "What are the values for Cond and Size, respectively?",
            '["Cond = 0.054","Size = 0.069"]',
        )
        self.assertEqual(
            score(reference_completion(ref), ref, finish_reason="stop")["reward"], 1
        )

    def test_unanswerable(self):
        self.assertEqual(score(INSUFFICIENT, U, finish_reason="stop")["reward"], 1)
        self.assertEqual(score(INSUFFICIENT, COUNT, finish_reason="stop")["reward"], 0)
        self.assertEqual(run_answer(U, "3")["reward"], 0)
        conflict = run_answer(U, "Not answerable.")
        self.assertEqual(
            (conflict["status_text_conflict"], conflict["reward"]), (True, 0)
        )

    def test_unresolved_and_mock_judge(self):
        ref = example("Which country?", "United Kingdom", "String")
        self.assertIsNone(run_answer(ref, "UK")["reward"])
        with TemporaryDirectory() as root:
            judge = Judge(root, transport=lambda _: '{"answer_score":1}')
            self.assertEqual(run_answer(ref, "UK", judge=judge)["reward"], 1)
            self.assertEqual(run_answer(COUNT, "4", judge=judge)["reward"], 0)
            self.assertEqual(judge.events, [])
            obj = example("What are the two countries?", '["Norway","France"]')
            judge = Judge(
                root, transport=lambda _: '{"pairs":[{"prediction":0,"reference":1}]}'
            )
            rec = run_answer(obj, ["France in Europe", "Norway"], judge=judge)
            self.assertEqual(rec["reward"], 1)

    def test_bad_reference(self):
        for change in (
            {"schema": "unknown"},
            {"items": []},
            {"shape": "array"},
            {"answerable": 1},
        ):
            with self.assertRaises(ValueError):
                validate_reference({**COUNT, **change})
