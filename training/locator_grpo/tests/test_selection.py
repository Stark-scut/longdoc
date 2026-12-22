import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from training.locator_grpo import data, selection
from training.reasoner_rl.docscope import lines


class SelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.plan = selection.candidates()
        # Synthetic outcomes and rankings, independent of the historical training scores.
        cls.scores = {r["qid"]: float(i % 7 != 0) for i, r in enumerate(cls.rows)}
        cls.ranks = {}
        for i, row in enumerate(cls.rows):
            pages = row["pages"]
            other = [p for p in range(row["n_pages"]) if p not in pages]
            cls.ranks[row["qid"]] = (other if i % 4 == 0 else pages + other)[:10]

    def test_candidates_match_the_real_training_history(self):
        self.assertEqual(len(self.plan["documents"]), 273)
        self.assertEqual(len(self.rows), 892)
        self.assertEqual(len({r["qid"] for r in self.rows}), 892)
        self.assertEqual(len({r["doc_id"] for r in self.rows}), 265)
        self.assertTrue(all(r["is_answerable"] and not r["excluded"] for r in self.rows))
        self.assertEqual(sum(len(r["pages"]) == 1 for r in self.rows), 391)
        self.assertEqual(sum(r["t2_full"] is None for r in self.rows), 23)
        self.assertEqual(Counter(r["t1_full"] for r in self.rows), {4: 488, 3: 134, 2: 79, 1: 59, 0: 132})
        self.assertEqual(sum(min(r["t1_full"], r["t2_full"] or 0) >= 3 for r in self.rows), 549)

    def test_corrupted_historical_reward_rejected(self):
        def mismatched(path):
            for row in lines(path):
                if path.name == "rewards_v2.jsonl":
                    row["rows"][0]["qid"] = "not-the-sampled-question"
                yield row

        with (
            patch.object(selection, "lines", mismatched),
            self.assertRaisesRegex(ValueError, "Mismatched LoRA-962"),
        ):
            selection.candidates()

    def test_stratified_selection_and_public_output(self):
        rows, summary = selection.select(self.rows, self.scores, top10=self.ranks)
        replay = selection.select(self.rows[::-1], self.scores, top10=self.ranks)
        self.assertEqual((rows, summary), replay)
        self.assertEqual(json.loads(json.dumps(summary)), summary)
        self.assertEqual(len({r["qid"] for r in rows}), 512)
        self.assertEqual(sum(len(r["pages"]) == 1 for r in rows), 224)
        self.assertTrue(all(self.scores[r["qid"]] == 1 for r in rows))
        self.assertGreater(
            summary["selected"]["t1_t2_both_at_least_3"] / len(rows),
            summary["eligible"]["t1_t2_both_at_least_3"] / summary["eligible"]["questions"],
        )
        self.assertGreater(len({r["doc_id"] for r in rows}), 190)
        for i in range(0, len(rows), 4):
            self.assertEqual(len({r["doc_id"] for r in rows[i : i + 4]}), 4)

        def strata(group):
            return Counter(
                (r["n_pages"] > 40, r["n_pages"] > 60, set(r["pages"]) <= set(self.ranks[r["qid"]]))
                for r in group
            )

        for single, target in ((True, 224), (False, 288)):
            pool = strata(
                r for r in self.rows if self.scores[r["qid"]] and (len(r["pages"]) == 1) == single
            )
            selected = strata(r for r in rows if (len(r["pages"]) == 1) == single)
            for k in pool:
                self.assertLess(abs(selected[k] - pool[k] * target / pool.total()), 1)

        with TemporaryDirectory() as folder:
            data.write_rows(Path(folder), rows)
            for row in lines(Path(folder) / "fixed.jsonl"):
                self.assertEqual(set(json.loads(row["solution"])), {"bench_row", "doc_id", "qid"})

    def test_quota_shortage_only_uses_full_scores(self):
        singles = [r["qid"] for r in self.rows if len(r["pages"]) == 1][:100]
        scores = {r["qid"]: 1 if len(r["pages"]) > 1 or r["qid"] in singles else 0.95 for r in self.rows}
        selected, summary = selection.select(self.rows, scores)
        self.assertEqual(len(selected), 512)
        self.assertEqual(sum(len(r["pages"]) == 1 for r in selected), 100)
        self.assertTrue(summary["quota_adjusted"])
        self.assertEqual(summary["selected"]["top10"], {"unknown": 512})

    def test_reject_bad_scores_and_rankings(self):
        qid = self.rows[1]["qid"]
        with self.assertRaisesRegex(ValueError, "512"):
            selection.select(self.rows, dict.fromkeys(self.scores, 0.99))
        for value in [None, float("nan"), True, 1.01, -0.1]:
            with self.assertRaises(ValueError):
                selection.select(self.rows, {**self.scores, qid: value})
        with self.assertRaises(ValueError):
            selection.select(self.rows, {})
        with self.assertRaises(ValueError):
            selection.select(self.rows + self.rows[:1], self.scores)
        for ranking in [[], [0] * 10, list(range(9)) + [1000]]:
            with self.assertRaises(ValueError):
                selection.select(self.rows, self.scores, top10={**self.ranks, qid: ranking})
