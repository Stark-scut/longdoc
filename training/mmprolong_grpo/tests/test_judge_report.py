"""Synthetic, offline Judge v3 replay and candidate isolation."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from training.mmprolong_grpo.judge_report import write_report
from training.mmprolong_grpo.reward_v3.judge import Judge
from training.mmprolong_grpo.reward_v3.scoring import reference_completion
from training.mmprolong_grpo.structure.answers import build_reference


def examples(qid, *, pending=False, prefix=False):
    ref = build_reference(
        {
            "question": "Who?" if pending else "How many rows?",
            "answer": "John Smith" if pending else "3",
            "kind": "single",
            "answer_format": "String" if pending else "Integer",
            "answerable": True,
            "id": qid,
        }
    )
    completion = reference_completion(ref)
    wrong = (
        completion.replace("John Smith", "Mr Smith")
        if pending
        else completion.replace('"3"', '"4"')
    )
    if prefix:
        wrong = "Explanation.\n" + wrong
    for draw_id in range(8):
        yield (
            {
                "qid": qid,
                "run_id": "pilot",
                "variant_uid": qid,
                "sampling_sha": "s",
                "draw_id": draw_id,
                "finish_reason": "stop",
                "is_truncated": False,
                "completion": wrong if draw_id == 7 else completion,
            },
            ref,
        )


class ReportTests(unittest.TestCase):
    def test_separate_modes(self):
        rows = [
            *examples("reasoning_000"),
            *examples("d_multi_local_001", prefix=True),
            *examples("d_multi_distributed_002", pending=True),
        ]
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            result = write_report(rows, Judge(), out)
            self.assertEqual(result, json.loads((out / "summary.json").read_text()))
            self.assertIn("multi_distributed", (out / "summary.md").read_text())
            self.assertEqual(result["strict"]["format_only"], 1)
            self.assertEqual(result["content"]["extracted"], 1)
            for mode, kept in [("strict", 1), ("content", 2)]:
                summary = result[mode]
                self.assertEqual(summary["groups"], 3)
                self.assertEqual(summary["kept"], kept)
                self.assertEqual(summary["pending"], 1)
                self.assertEqual(summary["by_kind"]["reasoning"]["kept"], 1)
                self.assertEqual(summary["by_kind"]["multi_distributed"]["unscored"], 1)
                scores = (out / f"{mode}_scores.jsonl").read_text().splitlines()
                self.assertEqual(len(scores), 24)
                groups = list(
                    map(
                        json.loads,
                        (out / f"{mode}_groups.jsonl").read_text().splitlines(),
                    )
                )
                self.assertEqual(groups[-1]["unscored"], [7])
                self.assertEqual(groups[-1]["reason"], "pending")
                candidates = list(
                    map(
                        json.loads,
                        (out / f"{mode}_candidates.jsonl").read_text().splitlines(),
                    )
                )
                self.assertEqual(len(candidates), kept)
                for row in candidates:
                    self.assertFalse(
                        set(row)
                        & {"reference", "completion", "advantages", "reward", "answer"}
                    )

    def test_no_online_or_duplicate_queries(self):
        with TemporaryDirectory() as tmp:
            live = Mock()
            with self.assertRaisesRegex(ValueError, "offline"):
                write_report([], live, Path(tmp))
            rows = list(examples("d_single_001"))
            with self.assertRaisesRegex(ValueError, "Noncontiguous"):
                write_report(
                    rows + list(examples("d_single_002")) + rows, Judge(), Path(tmp)
                )
