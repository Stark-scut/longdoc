"""Failure, isolation and grouping regressions with local fixtures."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from training.mmprolong_grpo.reward_v3.judge import Judge
from training.mmprolong_grpo.reward_v3.scoring import score
from training.mmprolong_grpo.screen.groups import classify
from training.mmprolong_grpo.structure.population import (
    group_documents,
    near_titles,
    possible_shortcut,
)
from training.mmprolong_grpo.structure.prescreen import check_reference
from training.mmprolong_grpo.tests.test_scoring import (
    COUNT,
    FIELDS,
    INSUFFICIENT,
    U,
    answer,
    example,
)
from training.mmprolong_grpo.trainer import batch, rewards, solution


def group(ref, *texts):
    return [
        {
            "run_id": "r",
            "sampling_sha": "p",
            "variant_uid": "v",
            "draw_id": i,
            **score(v, ref, finish_reason="stop"),
        }
        for i, v in enumerate(texts)
    ]


class PipelineTests(unittest.TestCase):
    def test_real_content(self):
        yes = answer("3")
        for val, reason in (
            (yes, "uniform"),
            (answer("4"), "content"),
            ("oops", "format_only"),
            (answer(["3"]), "structure_only"),
            (INSUFFICIENT, "a_status_only"),
        ):
            res = classify(group(COUNT, val, *([yes] * 7)))
            self.assertEqual(
                (res["reason"], res["keep"]), (reason, reason == "content")
            )
        records = group(COUNT, yes, answer("4"), *(["oops"] * 6))
        self.assertTrue(classify(records)["low_support"])
        self.assertFalse(classify(records, min_comparable=4)["keep"])
        a = answer(["13", "10"])
        b = answer(["0", "10"])
        self.assertTrue(classify(group(FIELDS, *([a, b] * 4)))["keep"])
        self.assertTrue(classify(group(U, yes, *([INSUFFICIENT] * 7)))["keep"])
        self.assertFalse(classify(group(U, "oops", *([INSUFFICIENT] * 7)))["keep"])

    def test_missing_or_duplicate(self):
        rows = group(COUNT, *([answer("3")] * 8))
        for field, value in [
            ("draw_id", 1),
            ("ref_sha", "other"),
            ("variant_uid", "T2"),
        ]:
            broken = [{**rows[0], field: value}, *rows[1:]]
            with self.assertRaises(ValueError):
                classify(broken)
        self.assertEqual(classify(rows[:-1])["missing"], [7])
        rows[0]["reward"] = None
        self.assertEqual(classify(rows)["unscored"], [0])

    def test_document_groups(self):
        docs = {
            "a": {
                "source_url": "https://arxiv.org/abs/2101.01234v2",
                "context_sha256": "X",
                "source_title": "One two three four",
            },
            "b": {
                "source_url": "https://arxiv.org/abs/2101.01234v1",
                "context_sha256": "Y",
                "source_title": "One two three four five",
            },
            "c": {
                "source_url": "https://example.com",
                "context_sha256": "Y",
                "source_title": "Z",
            },
        }
        self.assertEqual(set(group_documents(docs).values()), {"a"})
        self.assertEqual(list(near_titles(docs)), [("a", "b")])
        row = {
            "kind": "reasoning",
            "answer_format": "Integer",
            "question": "With 200 epochs for each of 10 folds, how many?",
            "answer": "2000",
        }
        self.assertTrue(possible_shortcut(row))
        self.assertFalse(
            possible_shortcut({**row, "question": "From pages 200 and 10, how many?"})
        )

    def test_self_tests(self):
        self.assertEqual(check_reference(FIELDS, Judge())[0], "swap_penalty")
        ref = example("Which two countries?", '["France","Italy"]')
        self.assertEqual(check_reference(ref, Judge())[0], "set_invariance")
        self.assertEqual(check_reference(U, Judge())[0], "self_only")

    def test_batch_and_error_barrier(self):
        j = Judge()
        env = solution(
            COUNT,
            data_version="test",
            variant="T1",
            pages=[4],
            input_sha="a" * 64,
            row_index=3,
            judge=j,
        )
        kwargs = {
            "request_id": ["abc"],
            "finish_reason": ["stop"],
            "is_truncated": [False],
            "messages": [
                [
                    {
                        "role": "user",
                        "content": "Question: How many rows?page_index=4 full page image:<image>",
                    }
                ]
            ],
        }
        samples = [answer("3")]
        local = batch(samples, [env], judge=j, **kwargs)
        self.assertEqual(local[0]["reward"], 1)
        for bad in ({"request_id": []}, {"messages": [[]]}, {"is_truncated": [None]}):
            with self.assertRaises(ValueError):
                batch(samples, [env], judge=j, **{**kwargs, **bad})
        with self.assertRaises(ValueError):
            batch(
                samples,
                [env.replace('"display": "3"', '"display": "4"')],
                judge=j,
                **kwargs,
            )
        dist = Mock()
        dist.is_initialized.return_value = False
        with TemporaryDirectory() as root:
            folder = Path(root) / "mmprolong_grpo" / "test"
            with patch.dict(os.environ, {"MMPROLONG_REPORT": str(folder)}, clear=True):
                self.assertEqual(rewards(samples, [env], None, kwargs, dist), [1])
                with self.assertRaisesRegex(RuntimeError, "unresolved"):
                    rewards(
                        samples,
                        [env],
                        None,
                        {**kwargs, "finish_reason": ["abort"]},
                        dist,
                    )
                event = json.loads((folder / "failed_v3.jsonl").read_text())
                self.assertIsNone(event["rows"][0]["reward"])
                dist.is_initialized.return_value = True
                dist.get_world_size.return_value = 2
                dist.get_rank.return_value = 0

                def gather(parts, entry):
                    parts[:] = [entry, ([], "remote failure")]

                dist.all_gather_object.side_effect = gather
                with self.assertRaisesRegex(RuntimeError, "remote failure"):
                    rewards(samples, [env], None, kwargs, dist)
                dist.broadcast_object_list.assert_called_once()
