"""CPU-only checks for the two-view pilot Judge workload."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from training.mmprolong_grpo import judge_workload
from training.mmprolong_grpo.judge_workload import (
    _checked_draws,
    extract_tail,
    inventory,
    score_both,
)
from training.mmprolong_grpo.pilot_store import Store, save
from training.mmprolong_grpo.reward_v3.judge import Judge
from training.mmprolong_grpo.reward_v3.scoring import digest
from training.mmprolong_grpo.structure.measure import file_sha
from training.mmprolong_grpo.tests.test_pilot_rollout import fake_reply
from training.mmprolong_grpo.tests.test_scoring import COUNT, answer, example


def draw(text, reason="stop"):
    return {
        "completion": text,
        "finish_reason": reason,
        "is_truncated": reason == "length",
        "run_id": "run",
        "variant_uid": "sample",
        "sampling_sha": "sampling",
        "draw_id": 0,
    }


class WorkloadTests(unittest.TestCase):
    def test_remaining_keeps_different_questions_from_one_document(self):
        store = Mock()
        store.rows = [
            {"qid": str(i), "document_id": "same", "group_id": "same", "seed": 8 * i}
            for i in range(2)
        ]
        with (
            TemporaryDirectory() as tmp,
            patch.object(judge_workload, "RELEASE", Path(tmp)),
            patch.object(judge_workload.remaining_inputs, "COUNT", 2),
            patch.object(judge_workload.remaining_inputs, "load", return_value=store),
            patch.object(judge_workload, "_checked_draws") as checked,
        ):
            (Path(tmp) / "train_candidates.jsonl").write_text(
                "".join(
                    json.dumps({**row, "reference": {}}) + "\n" for row in store.rows
                )
            )
            checked.return_value = [
                ({"request_id": str(i // 8)}, {}) for i in range(16)
            ]
            self.assertEqual(len(judge_workload.load_rows(remaining=True)), 16)
            checked.assert_called_once_with(store, {"0": {}, "1": {}})
            store.rows[1]["qid"] = "0"
            with self.assertRaisesRegex(ValueError, "duplicate rollout qid"):
                judge_workload.load_rows(remaining=True)

    def test_tail_recovery_is_unique_and_diagnostic(self):
        valid = answer("3")
        wrapped = "extra notes\n```json\n" + valid + "\n```\n"
        self.assertEqual(extract_tail(wrapped), valid)
        for text in (valid + valid, valid + " more", "nothing", answer(3)):
            self.assertIsNone(extract_tail(text))
        strict, shadow = score_both(draw(wrapped), COUNT, Judge())
        self.assertEqual(strict["route"], "format")
        self.assertEqual(shadow["reward"], 1)
        self.assertEqual(shadow["draw_id"], 0)
        for rec in score_both(draw(wrapped, "length"), COUNT, Judge()):
            self.assertEqual(rec["route"], "truncated")

    def test_native_keys_cover_later_items_and_deduplicate(self):
        ref = example("What are the two countries?", '["Norway","France"]')
        ordered = {**ref, "relation": "ordered", "binding": "position"}
        raw = draw(answer(["Kingdom of Norway", "Republic of France"]))
        extra = draw("prefix " + raw["completion"])
        rows = [(raw, ordered), (raw, ordered), (extra, ref)]
        with TemporaryDirectory() as tmp:
            transport = Mock(return_value='{"answer_score":1}')
            j = Judge(
                cache=tmp,
                model="example",
                version="test",
                max_context=16384,
                transport=transport,
            )
            tasks = inventory(rows, j)
            self.assertEqual(len(tasks), 3)
            self.assertEqual(sum(t[1] is None for t in tasks.values()), 2)
            transport.assert_not_called()
            self.assertEqual(list(Path(tmp).iterdir()), [])
            for key, args in tasks.items():
                if args[1] is not None:
                    transport.return_value = '{"pairs":[]}'
                j._run(*args)
                self.assertEqual(j.events[-1]["key"], key)
            self.assertEqual(transport.call_count, 3)
            self.assertEqual(inventory(rows, j), tasks)
            strict, shadow = score_both(raw, ordered, j)
            self.assertEqual(strict["reward"], 1)
            self.assertEqual(shadow, strict)
            self.assertEqual(transport.call_count, 3)

    def test_checkpoints_and_export_must_agree(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = {
                "qid": COUNT["qid"],
                "question": COUNT["question"],
                "pages": [0],
                "seed": 64,
                "image_sha256": ["page"],
                "ref_sha": digest(COUNT),
            }
            cfg = dict.fromkeys(
                ("run_id", "sampling_sha", "pilot_sha", "prompt_sha", "template_sha"),
                "frozen",
            )
            store = Store(root, [row], cfg)
            refs = {row["qid"]: COUNT}
            store.initialize()
            store.commit(0, 6, "local", fake_reply(0, "local"), 1.2)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                list(_checked_draws(store, refs))
            done = store.export()
            data = list(_checked_draws(store, refs))
            self.assertEqual(len(data), 8)
            with self.assertRaisesRegex(ValueError, "Reference changed"):
                list(_checked_draws(store, {row["qid"]: {}}))
            data[0][0]["completion"] = "changed"
            store.final.write_text("".join(json.dumps(x) + "\n" for x, _ in data))
            save(store.done, {**done, "rollouts_sha": file_sha(store.final)})
            with self.assertRaisesRegex(ValueError, "Export mismatch"):
                list(_checked_draws(store, refs))
