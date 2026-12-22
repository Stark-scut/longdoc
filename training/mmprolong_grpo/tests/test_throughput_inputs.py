"""CPU-only workload isolation and image request tests with synthetic records."""

import base64
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from training.mmprolong_grpo.throughput import inputs


def candidates():
    for s, (kind, count, hint, pilot, weight) in enumerate(inputs._STRATA):
        for i in range(pilot + 4 * weight + 6):
            doc = f"d{s}_{i}"
            yield {
                "status": "candidate",
                "split": "train",
                "answerable": True,
                "variant": "T1",
                "known_example": False,
                "qid": doc + "q",
                "question": "Which?",
                "document_id": doc,
                "group_id": doc,
                "kind": kind,
                "pages": list(range(count)),
                "raw_tokens": 100,
                "page_hint": hint,
                "ref_sha": "test",
                "answer": "must not appear",
            }


class ThroughputInputTests(unittest.TestCase):
    def test_matched_order_deterministic_disjoint_sets(self):
        rows = list(candidates())
        pilot, shards = inputs._sample(rows, 48, 20261221)
        self.assertEqual((pilot, shards), inputs._sample(reversed(rows), 48, 20261221))
        self.assertEqual(pilot, inputs._sample(rows, 96, 20261221)[0])
        self.assertEqual(
            Counter(r["kind"] for r in pilot),
            {
                "single": 250,
                "reasoning": 400,
                "multi_local": 250,
                "multi_distributed": 100,
            },
        )
        self.assertEqual(len(shards), 2)
        for shard in shards:
            self.assertEqual(len(shard["warmup"]), 2)
            self.assertEqual(len(shard["bench"]), 48)
            self.assertEqual({len(r["pages"]) for r in shard["bench"]}, {1, 2, 3, 4})
        for left, right in zip(shards[0]["bench"], shards[1]["bench"], strict=True):
            for key in ("kind", "page_hint"):
                self.assertEqual(left[key], right[key])
            self.assertEqual(len(left["pages"]), len(right["pages"]))
        all_rows = pilot + [
            r for shard in shards for r in shard["warmup"] + shard["bench"]
        ]
        self.assertEqual(len({r["document_id"] for r in all_rows}), 1100)
        self.assertEqual(len({r["seed"] + i for r in all_rows for i in range(8)}), 8800)
        self.assertNotIn("must not appear", json.dumps(all_rows))

    def test_never_fill_quotas_with_nontraining_or_duplicate_groups(self):
        for change in (
            {"variant": "U"},
            {"answerable": False},
            {"split": "blind"},
            {"split": "dev"},
            {"group_id": "same"},
            {"status": "review"},
            {"known_example": True},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                inputs._sample(({**r, **change} for r in candidates()), 48, 123)
        self.assertEqual(sum(inputs._weights(17)), 17)
        with self.assertRaises(ValueError):
            inputs._weights(0)

    def test_payload_has_only_original_images_and_question(self):
        row = {**next(candidates()), "pages": [0, 5], "seed": 17, "image_sha256": []}
        image_bytes = [b"original one", b"original two"]
        with TemporaryDirectory() as temp, patch.object(inputs, "SOURCE", Path(temp)):
            for name, data in zip(inputs._images(row), image_bytes, strict=True):
                p = Path(temp) / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
                row["image_sha256"].append(hashlib.sha256(data).hexdigest())
            req = inputs.request(row, "frozen")
            row["image_sha256"][0] = "corrupt"
            with self.assertRaisesRegex(ValueError, "page changed"):
                inputs.request(row, "frozen")
        self.assertEqual(req["model"], "frozen")
        self.assertEqual((req["n"], req["seed"], req["max_tokens"]), (8, 17, 1024))
        self.assertEqual(
            (req["temperature"], req["top_p"], req["top_k"]), (0.8, 1.0, 0)
        )
        self.assertFalse(req["chat_template_kwargs"]["enable_thinking"])
        for forbidden in (
            "must not appear",
            "OCR",
            "crop",
            row["document_id"],
            row["qid"],
            "page_hint",
        ):
            self.assertNotIn(forbidden, json.dumps(req))
        parts = req["messages"][1]["content"]
        self.assertEqual(
            [p["text"] for p in parts if p["type"] == "text"],
            [
                "Question: Which?",
                "\npage_index=0 full page image:",
                "\npage_index=5 full page image:",
            ],
        )
        self.assertEqual(
            [
                base64.b64decode(
                    p["image_url"]["url"].removeprefix("data:image/webp;base64,")
                )
                for p in parts[2::2]
            ],
            image_bytes,
        )

    def test_checks_page_contract(self):
        row = next(candidates())
        for pages in ([], [True], [1, 0], [-1], [0, 0], [0, 1, 2, 3, 4]):
            with self.assertRaises(ValueError):
                inputs._images({**row, "pages": pages})
        with self.assertRaises(ValueError):
            inputs._images({**row, "document_id": "../escape"})
