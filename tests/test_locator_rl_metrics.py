"""Small offline checks of controller-independent evidence and paired scores."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent.logging import atomic, read
from agent.loop import FINAL_REASONER_SOURCE
from agent.tools import INITIAL_SEARCH_SOURCE
from evaluations.agent import locator_rl_metrics as metrics


def event(tool, value, source="model", ok=True):
    return json.dumps(
        {
            "event": "tool_result",
            "source": source,
            "name": tool,
            "outcome": {"ok": ok, "result": value},
        }
    )


class TestLocatorMetrics(unittest.TestCase):
    def test_submission(self):
        with TemporaryDirectory() as temp:
            trace = Path(temp) / "trace.jsonl"
            trace.write_text(
                "\n".join(
                    [
                        event("search", [], INITIAL_SEARCH_SOURCE, ok=False),
                        event("search", [{"page": 3}]),
                        event("call_reasoner", {"_input_pages": [2]}),
                        event(
                            "call_reasoner",
                            {"_input_pages": [2, 3]},
                            "controller_correction",
                        ),
                        event("call_reasoner", {}, ok=False),
                        event(
                            "call_reasoner",
                            {"_input_pages": [2, 3, 4]},
                            FINAL_REASONER_SOURCE,
                        ),
                    ]
                )
            )
            self.assertEqual(metrics._policy(trace), (None, {2, 3}))

    def test_baseline_guard(self):
        with self.assertRaisesRegex(ValueError, "baseline"):
            metrics.report(Path("."), Path.cwd())

    @patch.object(metrics, "verify_cohort")
    def test_pair(self, verify):
        with TemporaryDirectory() as temp:
            old, new = Path(temp) / "old", Path(temp) / "new"
            case = {
                "_sample_index": 7,
                "question": "Q",
                "answer": "5",
                "answer_format": "Str",
                "doc_id": "a.pdf",
                "evidence_pages": "[1, 2]",
            }
            for root, score, source in (
                (old, 0, FINAL_REASONER_SOURCE),
                (new, 1, "model"),
            ):
                atomic(root / "snapshot/inputs/cases.json", [case])
                atomic(
                    root / "snapshot/inputs/assets.json",
                    {"a": [{"kind": "page", "page": i} for i in (0, 1)]},
                )
                atomic(root / "run_config.json", {"schema": 3, "fingerprint": "abc"})
                atomic(
                    root / "summary.json",
                    {
                        "run_finished": True,
                        "processed": 1,
                        "accuracy": score,
                        "f1": score,
                        "scored": 1,
                        "scoring_errors": 0,
                    },
                )
                atomic(
                    root / "merged.json",
                    [
                        dict(
                            case,
                            score=score,
                            agent_trace="attempt_0001.jsonl",
                            read_pages=[0, 1],
                            evidence_memory={"pages": [0, 1]},
                            stop_reason="reasoner_answerable",
                        )
                    ],
                )
                folder = root / "samples/sample_0007"
                folder.mkdir(parents=True)
                (folder / "attempt_0001.jsonl").write_text(
                    "\n".join(
                        [
                            event("search", [{"page": 0}], INITIAL_SEARCH_SOURCE),
                            event("read_page", {"pages": [0, 1]}),
                            event("store", {"added_pages": [0, 1]}),
                            event("call_reasoner", {"_input_pages": [0, 1]}, source),
                        ]
                    )
                )
            data = metrics.report(new, old)
            self.assertEqual(verify.call_count, 2)
            self.assertEqual(data["paired"], {"improved": 1, "declined": 0, "unchanged": 0})
            self.assertEqual(data["delta"]["recovered"], 1)
            self.assertEqual(data["baseline"]["policy_page_f2"], 0)
            self.assertEqual(data["baseline"]["memory_page_f2"], 1)
            self.assertEqual(data["locator_rl"]["cross_page_full"], 1)
            self.assertEqual(read(new / "comparison.json"), data)
            for name in (
                "comparison.json",
                "comparison.md",
                "evidence_coverage.json",
                "evidence_coverage.md",
            ):
                self.assertTrue((new / name).is_file())
                self.assertFalse((old / name).exists())
