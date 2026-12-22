"""Offline checks for cache reuse across the local Judge endpoint change."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from agent.logging import atomic, read, sha
from evaluations.agent import locator_retry_judge as judge


class RetryJudgeTest(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.old, self.new = root / "old", root / "new"
        self.folder = self.old / "judge_v11"
        self.plan = {
            "source_sha256": "old",
            "model": "p2-extract-v3",
            "base_url": "tunnel",
        }
        atomic(self.folder / "plan.json", self.plan)
        atomic(
            self.folder / "result.json",
            {"plan": self.plan, "metrics": {"judge_mean": 50}},
        )
        self.metrics = {"acc_pct": 50, "f1_pct": 51, "errors": 1}
        atomic(self.old / "official.json", {"merged_sha": "old", "metrics": self.metrics})
        self.cache = self.folder / "cache/keep.json"
        atomic(
            self.cache,
            {
                "request_id": "keep",
                "attempts": [{"raw": '{"answer_score":1}'}],
                "score": 1,
            },
        )
        self.cases = [{"id": 1, "request_id": "keep"}, {"id": 2, "request_id": None}]
        self.new_cases = [dict(self.cases[0]), {"id": 2, "request_id": "new"}]

        def plan(folder):
            cases = self.cases if folder == self.old else self.new_cases
            keys = [c["request_id"] for c in cases if c["request_id"]]
            return (
                dict(self.plan, source_sha256=folder.name, base_url="local"),
                cases,
                {k: ({}, None) for k in keys},
            )

        self.enterContext(patch.object(judge.rl, "judge_plan", side_effect=plan))
        self.finish = self.enterContext(patch.object(judge.rl, "finish"))

    def test_reuse_and_resume(self):
        def score(folder, cfg):
            dest = folder / "judge_v11"
            self.assertEqual(read(dest / "cache/keep.json"), read(self.cache))
            self.assertFalse((dest / "cache/new.json").exists())
            atomic(dest / "result.json", {"metrics": {"judge_mean": 100}})
            atomic(
                folder / "official.json",
                {"metrics": {"acc_pct": 72, "f1_pct": 74, "errors": 0}},
            )

        self.finish.side_effect = score
        digest = sha(self.cache)
        for _ in range(2):
            judge.finish(self.old, self.new, {2}, {})
        self.assertEqual(sha(self.cache), digest)
        self.assertFalse((self.old / "before_after.json").exists())
        report = read(self.new / "before_after.json")
        self.assertEqual(report["delta_pp"], {"acc": 22, "f1": 23, "judge": 50})
        self.assertEqual(report["retained"], 1)
        self.assertEqual(report["reused_original_judge_requests"], 1)

    def test_refuse_corrupt_cache_or_changed_plan(self):
        atomic(self.cache, dict(read(self.cache), score=0))
        with self.assertRaisesRegex(ValueError, "verdict"):
            judge.verify(self.old)
        self.plan["model"] = "other-judge"
        with self.assertRaisesRegex(ValueError, "settings"):
            judge.verify(self.old)

    def test_refuse_shared_cache_or_conflicting_resume(self):
        cache = self.new / "judge_v11/cache"
        cache.parent.mkdir(parents=True)
        cache.symlink_to(self.folder / "cache")
        with self.assertRaisesRegex(ValueError, "own Judge"):
            judge.finish(self.old, self.new, {2}, {})
        cache.unlink()
        atomic(cache / "keep.json", dict(read(self.cache), score=0))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            judge.finish(self.old, self.new, {2}, {})
        self.finish.assert_not_called()
        self.assertEqual(read(self.cache)["score"], 1)

    def test_refuse_changed_untouched_question_or_same_directory(self):
        self.new_cases[0]["request_id"] = "another"
        with self.assertRaisesRegex(ValueError, "Unselected"):
            judge.finish(self.old, self.new, {2}, {})
        with self.assertRaisesRegex(ValueError, "separate"):
            judge.finish(self.old, self.old, {2}, {})
        self.finish.assert_not_called()
        self.assertFalse(self.new.exists())
