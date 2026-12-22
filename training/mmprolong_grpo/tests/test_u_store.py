"""Offline checkpoint and export contracts for T1 and native U."""

import json
import tempfile
import unittest
from pathlib import Path

from training.mmprolong_grpo.pilot_store import Store, digest
from training.mmprolong_grpo.tests.test_pilot_rollout import fake_reply


class VariantStoreTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.row = {
            "qid": "q",
            "seed": 8,
            "question": "Which?",
            "pages": [0, 10],
            "image_sha256": ["a", "b"],
            "ref_sha": "ref",
        }
        self.config = dict.fromkeys(
            ("prompt_sha", "template_sha", "sampling_sha", "pilot_sha", "run_id"),
            "stable",
        )

    def store(self, **labels):
        return Store(self.root, [{**self.row, **labels}], self.config)

    def test_legacy_t1_keys_unchanged(self):
        original = self.store().keys(0)
        explicit = self.store(variant="T1", answerable=True, kind="single")
        self.assertEqual(explicit.keys(0), original)
        self.assertIs(original["answerable"], True)
        self.assertEqual(original["variant"], "T1")
        image_input = digest(["stable", "stable", "Which?", [0, 10], ["a", "b"]])
        self.assertEqual(original["input_sha"], image_input)
        self.assertEqual(
            original["variant_uid"],
            digest(["stable", "q", "T1", [0, 10], image_input, "ref"]),
        )

    def test_u_resume_and_export(self):
        store = self.store(variant="U", answerable=False, kind="unanswerable")
        store.initialize()
        store.commit(0, 4, "mock", fake_reply(0, "mock"), 0.1)
        resumed = self.store(variant="U", answerable=False)
        self.assertEqual(resumed.pending(), [])
        record = resumed.read(0)
        self.assertIs(record["answerable"], False)
        self.assertEqual(record["variant"], "U")
        self.assertEqual(
            record["variant_uid"],
            digest(["stable", "q", "U", [0, 10], record["input_sha"], "ref"]),
        )
        with self.assertRaisesRegex(ValueError, "Checkpoint mismatch"):
            self.store().pending()
        self.assertEqual(resumed.export()["rollouts"], 8)
        draws = list(map(json.loads, resumed.final.read_text().splitlines()))
        self.assertEqual([r["draw_id"] for r in draws], list(range(8)))
        for draw in draws:
            self.assertIs(draw["answerable"], False)
            self.assertEqual(draw["variant"], "U")
            self.assertEqual(draw["variant_uid"], record["variant_uid"])
            self.assertEqual(draw["pages"], [0, 10])

    def test_invalid_labels_rejected_before_generation(self):
        for labels in (
            {"variant": "U"},
            {"answerable": False},
            {"kind": "unanswerable"},
            {"variant": "U", "answerable": True},
            {"variant": "U", "answerable": 0},
            {"variant": "T1", "answerable": False},
            {"variant": "U", "answerable": False, "kind": "single"},
            {"variant": "unknown", "answerable": False},
        ):
            with (
                self.subTest(labels=labels),
                self.assertRaisesRegex(ValueError, "variant/answerable"),
            ):
                self.store(**labels)
