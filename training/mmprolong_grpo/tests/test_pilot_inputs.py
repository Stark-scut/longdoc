"""Exercise the pilot's split, sampling and reference checks without local data."""

import unittest

from training.mmprolong_grpo import pilot_inputs as pilot
from training.mmprolong_grpo.reward_v3.scoring import digest
from training.mmprolong_grpo.throughput import inputs


def sample(i):
    qid = f"q{i}"
    return {
        "qid": qid,
        "document_id": f"d{i}",
        "group_id": f"g{i}",
        "seed": int.from_bytes(inputs._hash(42, "draw|" + qid)[:7], "big") * 8,
    }


class PilotTests(unittest.TestCase):
    def test_timing_leaks_and_draw_seeds(self):
        work = {
            "seed": 42,
            "per_gpu": 1,
            "shards": [
                {"warmup": [sample(i), sample(i + 1)], "bench": [sample(i + 2)]}
                for i in (1, 4)
            ],
        }
        pilot._validate_groups([sample(0)], work)
        for i in (1, 6):
            for key, value in sample(i).items():
                with (
                    self.subTest(i=i, key=key),
                    self.assertRaisesRegex(ValueError, key),
                ):
                    pilot._validate_groups([{**sample(0), key: value}], work)
        with self.assertRaisesRegex(ValueError, "draw seeds"):
            pilot._validate_groups([{**sample(0), "seed": 1}], work)
        work["shards"][1]["bench"].clear()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            pilot._validate_groups([sample(0)], work)

    def test_frozen_reference(self):
        ref = {"qid": "q0", "question": "How many?", "answerable": True}
        row = {
            **sample(0),
            "question": ref["question"],
            "pages": [1],
            "kind": "single",
            "page_hint": False,
            "raw_tokens": 1200,
            "ref_sha": digest(ref),
        }
        candidate = {
            **row,
            "reference": ref,
            "status": "candidate",
            "variant": "T1",
            "split": "train",
            "known_example": False,
            "answerable": True,
        }
        pilot._check_candidates([row], [candidate])
        for key, value in {
            "reference": {**ref, "answer": 2},
            "status": "review",
            "variant": "T2",
            "split": "eval",
            "known_example": True,
            "answerable": False,
            "document_id": "other",
            "group_id": "other",
            "question": "different?",
            "pages": [2],
            "ref_sha": "changed",
        }.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "mismatch"):
                pilot._check_candidates([row], [{**candidate, key: value}])
        with self.assertRaisesRegex(ValueError, "missing"):
            pilot._check_candidates([row], [])
        with self.assertRaisesRegex(ValueError, "mismatch"):
            pilot._check_candidates([row], [candidate, candidate])
