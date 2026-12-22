"""Offline retry selection, fault classification and fixed-denominator aggregation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from agent.evaluation import aggregate, result_path
from agent.logging import atomic, read, sha
from agent.scoring import RAW_PROTOCOL_ROUTE
from agent.tools import INITIAL_SEARCH_SOURCE
from evaluations.agent import locator_retry_data as retry
from evaluations.agent import locator_rl_metrics as metrics


def make_run(root, items):
    cases = []
    config = {
        "colembed": {"index_id": "MMLongBench-Doc"},
        "roles": {
            "locator": {"checkpoint_identity": "128"},
            "reasoner": {"checkpoint_identity": "458"},
            "extractor": {"model": "p2-extract-v3"},
        },
        "reasoner_v5c": True,
        "controller_final_reasoner": True,
    }
    for i, kind, score in items:
        case = {
            "_sample_index": i,
            "doc_id": "doc.pdf",
            "question": f"Question {i}",
            "answer": "yes",
            "answer_format": "Str",
            "evidence_pages": "[1]",
        }
        cases.append(case)
        path = result_path(root, i)
        trace = path.parent / "attempt_0001.jsonl"
        events = [
            {
                "event": "sample_start",
                "sample_index": i,
                "doc_id": "doc.pdf",
                "question": case["question"],
            }
        ]
        dynamic = kind in {"dynamic", "both", "invalid_arguments"}
        sources = [INITIAL_SEARCH_SOURCE] + (["model"] if dynamic else [])
        for source in sources:
            failed = source == "model" or kind in {"initial", "both"}
            outcome = {"ok": True, "result": [{"page": 0}]}
            if failed:
                code = "invalid_arguments" if kind == "invalid_arguments" else "retrieval_error"
                outcome = {"ok": False, "error": {"code": code, "message": "timed out"}}
            events.append(
                {
                    "event": "tool_result",
                    "source": source,
                    "name": "search",
                    "outcome": outcome,
                }
            )
        stop = {
            "dynamic": "retrieval_error",
            "both": "retrieval_error",
            "protocol": "reasoner_protocol_error",
            "network": "network_error",
            "limit": "max_rounds",
        }.get(kind, "reasoner_answerable")
        status = {"max_rounds": "incomplete", "reasoner_answerable": "completed"}.get(stop, "error")
        result = {
            "stop_reason": stop,
            "execution_status": status,
            "tool_counts": {"search": len(sources)},
            "evidence_pages": [],
            "controller_fallback_calls": int(kind == "protocol"),
        }
        events.append({"event": "session_end", "result": result.copy()})
        scoring = "scored" if status == "completed" or kind == "protocol" else "not_answered"
        if kind == "scoring":
            scoring = "error"
            events.append({"event": "scoring_error", "error": "timeout"})
        if scoring == "scored":
            result["pred"] = "yes" if score else "no"
            events.append({"event": "offline_score", "score": score, "pred": result["pred"]})
        if kind == "protocol":
            result["scoring_route"] = RAW_PROTOCOL_ROUTE
        result.update(
            sample_index=i,
            input_fingerprint=root.name,
            agent_trace=str(trace),
            latest_trace=str(trace),
            scoring_status=scoring,
            score=score,
        )
        atomic(path, result)
        trace.write_text("".join(json.dumps(dict(sequence=n, **e)) + "\n" for n, e in enumerate(events, 1)))
    atomic(
        root / "run_config.json",
        {"schema": 3, "total": len(cases), "fingerprint": root.name, "config": config},
    )
    atomic(root / retry.CASES, cases)
    atomic(root / retry.ASSETS, {"doc": [{"page": 0, "kind": "page"}]})
    aggregate(root, persist=True)
    return root


class RetryDataTest(TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(retry, "verify_cohort"))
        self.enterContext(patch.object(retry, "EXPECTED", {"initial": 1, "dynamic": 1}))
        self.original = make_run(self.tmp / "old", [(3, "initial", 1), (5, "ok", 1), (8, "dynamic", 0)])
        self.dest = self.tmp / "report"

    def test_hidden_search_and_distinct_cohort(self):
        self.assertEqual(retry.select(self.original), {3: "initial", 8: "dynamic"})
        overlap = make_run(self.tmp / "overlap", [(3, "both", 0)])
        with self.assertRaisesRegex(ValueError, "disjoint"):
            retry.select(overlap)

    def test_retry_only_technical_failures(self):
        limit = {"message": "At most 128 image(s) may be provided in one prompt."}
        self.assertFalse(retry._technical("http_400", limit))
        self.assertTrue(retry._technical("http_400", {"message": "Bad Request"}))
        self.assertFalse(retry._technical("context_limit"))
        run = make_run(
            self.tmp / "batch",
            [
                (1, "initial", 1),
                (2, "dynamic", 0),
                (3, "network", 0),
                (4, "scoring", 0),
                (5, "protocol", 0),
                (6, "limit", 0),
                (7, "invalid_arguments", 1),
            ],
        )
        self.assertEqual(set(retry.problems(run)), {1, 2, 3, 4})

    def test_first_clean_even_if_score_drops(self):
        first = make_run(self.tmp / "first", [(3, "ok", 0), (8, "initial", 1)])
        second = make_run(self.tmp / "second", [(8, "protocol", 0)])
        with self.assertRaisesRegex(ValueError, "unresolved"):
            retry.combine(self.original, [first], self.dest)
        self.assertFalse(self.dest.exists())
        old = read(self.original / "merged.json")
        before = sha(self.original / "merged.json")
        retry.combine(self.original, [first, second], self.dest)
        retry.combine(self.original, [first, second], self.dest)
        self.assertEqual(sha(self.original / "merged.json"), before)
        rows = read(self.dest / "merged.json")
        self.assertEqual(rows[1], old[1])
        self.assertEqual([r["score"] for r in rows], [0, 1, 0])
        manifest = read(self.dest / "repair.json")
        self.assertEqual(manifest["replacements"]["8"]["batch"], 2)
        self.assertEqual(manifest["replacements"]["3"]["source_fingerprint"], "first")
        summary = manifest["after"]
        self.assertEqual(summary["raw_protocol_fallback"]["attempted"], 1)
        self.assertEqual(summary["controller_final_reasoner"]["attempted"], 1)
        self.assertEqual(
            summary["stop_reasons"],
            {"reasoner_answerable": 2, "reasoner_protocol_error": 1},
        )
        with patch.object(metrics, "verify_cohort"):
            tally, _, _ = metrics._collect(self.dest)
        self.assertAlmostEqual(tally["accuracy"], 1 / 3)

    def test_mismatched_inputs_and_incomplete_traces(self):
        batch = make_run(self.tmp / "batch", [(3, "ok", 1), (8, "limit", 0)])
        cases = read(batch / retry.CASES)
        cases[0]["evidence_pages"] = "[2]"
        atomic(batch / retry.CASES, cases)
        with self.assertRaisesRegex(ValueError, "outstanding"):
            retry.combine(self.original, [batch], self.dest)
        trace = Path(read(batch / "merged.json")[0]["agent_trace"])
        trace.write_text("\n".join(trace.read_text().splitlines()[:-1]))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            retry.problems(batch)
        with self.assertRaisesRegex(ValueError, "separate"):
            retry.combine(self.original, [], self.original)
