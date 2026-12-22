"""CPU checks for offline DocScope analysis. No server is required."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from agent.logging import atomic, read, sha
from agent.loop import FINAL_REASONER_SOURCE
from agent.tools import INITIAL_SEARCH_SOURCE
from training.docscope_grpo.structured_answers import SCHEMA
from training.locator_grpo.rollout import score
from training.reasoner_rl.docscope import jsonl, lines


def event(name, result, source="model"):
    return {"event": "tool_result", "source": source, "name": name, "outcome": {"ok": True, "result": result}}


def submit(pages, answer=None, source="model"):
    response = {"_input_pages": pages, "status": "answerable" if answer else "insufficient"}
    if answer:
        response["answer"] = answer
    return event("call_reasoner", response, source)


class OfflineTests(TestCase):
    def setUp(self):
        quiet = patch.object(score, "print", create=True)
        quiet.start()
        self.addCleanup(quiet.stop)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        ref = {"qid": "q0", "index": 0, "doc_id": "d0", "question": "Which color?"}
        self.ref = dict(
            ref, schema=SCHEMA, is_answerable=True, kind="text", pages=[2, 5], gold="blue", aliases=[]
        )
        self.records = []
        self.search = [
            event("search", [{"page": 2}, {"page": 1}], INITIAL_SEARCH_SOURCE),
            event("search", [{"page": 5}, {"page": 2}]),
        ]
        for i in range(8):
            trace = f"traces/{i}.jsonl"
            jsonl(self.root / trace, [*self.search, submit([2, 5], "blue")])
            self.records.append(
                dict(
                    ref,
                    rollout_id=i,
                    trace=trace,
                    stop_reason="reasoner_answerable",
                    read_pages=[1, 2, 5],
                    evidence_pages=[2, 5],
                    raw_answer="blue",
                    technical_error=None,
                    over_grpo_budget=False,
                )
            )
        source = patch.object(score.data, "SOURCE", self.root)
        source.start()
        self.addCleanup(source.stop)
        self.publish()

    def publish(self):
        for row in self.records:
            row["trace_sha256"] = sha(self.root / row["trace"])
        jsonl(self.root / "annotations.jsonl", [self.ref])
        jsonl(self.root / "merged.jsonl", self.records)
        atomic(
            self.root / "summary.json",
            {"complete": True, "total": 8, "merged_sha256": sha(self.root / "merged.jsonl")},
        )

    def test_policy_and_controller_use_distinct_submissions(self):
        jsonl(
            self.root / "traces/0.jsonl",
            [*self.search, submit([2]), submit([2, 5], "blue", FINAL_REASONER_SOURCE)],
        )
        jsonl(self.root / "traces/1.jsonl", [*self.search, submit([2, 5], "blue", FINAL_REASONER_SOURCE)])
        jsonl(self.root / "traces/2.jsonl", self.search)
        self.records[2].update(stop_reason="max_rounds", raw_answer=None)
        self.publish()
        with patch.object(score.httpx, "Client", side_effect=AssertionError("network not allowed")):
            score.main(["--output", str(self.root)])
        out = self.root / "analysis/rules"
        a, b, c, *_ = lines(out / "scores.jsonl")
        self.assertEqual(a["initial"]["recall"], 0.5)
        self.assertEqual(a["search"]["recall"], 1)
        self.assertEqual(a["read"]["f2"], 10 / 11)
        self.assertEqual(a["store"]["recall"], 1)
        self.assertEqual(a["submitted"]["recall"], 1)
        self.assertEqual(a["policy"]["recall"], 0.5)
        self.assertEqual(a["final_answer_score"], 1)
        self.assertEqual(a["policy_answer_score"], 0)
        self.assertAlmostEqual(a["joint_v1"], 0.5 * 5 / 9)
        self.assertEqual(b["final_answer_score"], 1)
        self.assertIsNone(b["policy_answer_score"])
        self.assertEqual(b["joint_v1"], 0)
        self.assertIsNone(c["final_answer_score"])
        self.assertIsNone(c["last_submission_score"])
        self.assertEqual(read(out / "summary.json")["variable_joint_groups"], 1)
        group = next(lines(out / "groups.jsonl"))
        self.assertGreater(group["nonzero_advantages"], 0)
        self.assertTrue(group["first4_core"])
        self.assertFalse(group["last4_core"])
        self.assertAlmostEqual(group["p_core4"], 1 - 5 / 70)

    def test_pending_verdict_does_not_count_as_zero(self):
        for i in (0, 1):
            jsonl(self.root / self.records[i]["trace"], [*self.search, submit([2, 5], "azure")])
            self.records[i]["raw_answer"] = "azure"
        self.publish()
        args = ["--output", str(self.root)]
        score.main(args)
        rules = self.root / "analysis/rules"
        a = next(lines(rules / "scores.jsonl"))
        self.assertIsNone(a["joint_v1"])
        self.assertIsNone(a["final_answer_score"])
        self.assertEqual(read(rules / "summary.json")["pending_trajectories"], 2)
        self.assertIsNone(next(lines(rules / "groups.jsonl"))["joint_range"])
        self.assertIsNone(next(lines(rules / "groups.jsonl"))["nonzero_advantages"])
        judge = Mock(return_value=(1, {"judge_key": "key"}))
        with (
            patch.object(score.structured_judge, "Judge", return_value=judge),
            patch.object(score.httpx, "Client"),
        ):
            score.main([*args, "--judge-url", "http://127.0.0.1:28785/v1"])
        judge.check_model.assert_called_once()
        judge.assert_called_once()
        full = self.root / "analysis/judged"
        self.assertEqual(next(lines(full / "scores.jsonl"))["joint_v1"], 1)
        self.assertEqual(read(full / "summary.json")["pending_trajectories"], 0)
        self.assertEqual(read(rules / "summary.json")["pending_trajectories"], 2)

    def test_unanswerable_or_missing_gold_pages(self):
        self.records[0].update(stop_reason="max_rounds", raw_answer=None)
        jsonl(self.root / "traces/0.jsonl", [*self.search, submit([2, 5])])
        for answerable, pages in ((True, []), (False, [2, 5])):
            self.ref.update(is_answerable=answerable, pages=pages)
            self.publish()
            score.main(["--output", str(self.root)])
            row = next(lines(self.root / "analysis/rules/scores.jsonl"))
            self.assertIsNone(row["store"])
            self.assertIsNone(row["joint_v1"])
            self.assertIsNone(row["final_answer_score"])
            self.assertEqual(row["last_submission_score"], float(not answerable))

    def test_refuse_unverified_or_inconsistent_rollouts_before_judge(self):
        args = ["--output", str(self.root), "--judge-url", "http://127.0.0.1:28785/v1"]
        with patch.object(score.httpx, "Client", side_effect=AssertionError("network not allowed")):
            for key, bad in (("complete", False), ("total", 7), ("merged_sha256", "stale")):
                self.publish()
                summary = self.root / "summary.json"
                atomic(summary, {**read(summary), key: bad})
                with self.assertRaises(ValueError):
                    score.main(args)
            for key, bad in (("technical_error", "timeout"), ("question", "other"), ("rollout_id", 1)):
                old = self.records[0][key]
                self.records[0][key] = bad
                self.publish()
                with self.assertRaises(ValueError):
                    score.main(args)
                self.records[0][key] = old
            self.publish()
            jsonl(self.root / "traces/0.jsonl", [*self.search, submit([2], "blue")])
            with self.assertRaisesRegex(ValueError, "changed trace"):
                score.main(args)
