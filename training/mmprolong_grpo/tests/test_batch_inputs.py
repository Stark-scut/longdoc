"""Local checks for the 4000-question selection and background worker arguments."""

import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from training.mmprolong_grpo import batch_inputs as batch
from training.mmprolong_grpo import rollout


def item(i, **changes):
    return {
        "qid": f"q{i}",
        "document_id": f"d{i}",
        "group_id": f"g{i}",
        "kind": "reasoning",
        "pages": [0],
        "raw_tokens": 100 + i,
        "ref_sha": f"r{i}",
        "question": "How many?",
        "page_hint": False,
        "status": "candidate",
        "split": "train",
        "known_example": False,
        "variant": "T1",
        "answerable": True,
        "answer": "hidden",
        "reference": {"secret": True},
        **changes,
    }


class BatchTests(unittest.TestCase):
    def test_isolation_balanced_queues_and_reproducibility(self):
        quota = {"reasoning_multi": 2, "reasoning": 2, "single": 2}
        candidates = [
            item(0),
            item(1, group_id="g0"),
            item(2, document_id="d0"),
            item(3, known_example=True),
            item(4, split="dev"),
            item(5, variant="T2"),
            item(6, status="review"),
            item(7, answerable=False),
            item(8, pages=[0, 1]),
            item(9, pages=[0, 1]),
            item(10),
            item(11),
            item(12, kind="single"),
            item(13, kind="single"),
            item(14, group_id="g8"),
        ]
        rows = batch._select(candidates, [item(0)], 42, quota)
        self.assertEqual(
            rows, batch._select(reversed(candidates), [item(0)], 42, quota)
        )
        self.assertEqual({r["qid"] for r in rows}, {f"q{i}" for i in range(8, 14)})
        self.assertEqual(len({r["group_id"] for r in rows}), 6)
        self.assertEqual(len({r["seed"] for r in rows}), 6)
        for r in rows:
            self.assertNotIn("answer", r)
            self.assertNotIn("reference", r)
            self.assertEqual(r["seed"] % 8, 0)
        for k in (0, 1):
            self.assertEqual(
                Counter(map(batch._layer, rows[k::2])), dict.fromkeys(quota, 1)
            )
        with self.assertRaisesRegex(ValueError, "Unable to balance"):
            batch._select(candidates, [item(0)], 42, {"reasoning_multi": 4})

    def test_batch_cli_defaults(self):
        for n, root in [(4000, batch.ROOT), (1000, rollout.ROOT)]:
            with (
                patch.object(sys, "argv", ["rollout", "watch", "--batch", str(n)]),
                patch.object(rollout, "status") as show,
            ):
                rollout.main()
            show.assert_called_once_with(root.resolve(), watch=True)
        with (
            patch.object(
                sys,
                "argv",
                ["rollout", "check", "--batch", "4000", "--root", str(rollout.ROOT)],
            ),
            patch.object(sys, "stderr", io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            rollout.main()

    def test_background_arguments_without_devices_or_processes(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(rollout, "_load") as load,
            patch.object(rollout.servers, "preflight"),
            patch.object(
                rollout.subprocess, "Popen", return_value=Mock(pid=11)
            ) as spawn,
            redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp)
            load.return_value.pending.return_value = list(range(4000))
            rollout._launch(root, [6, 7], [25166, 25167], 128, 16, batch=4000)
            load.assert_called_once_with(root, batch=4000)
            cmd = spawn.call_args.args[0]
            for key, value in {
                "--batch": "4000",
                "--root": tmp,
                "--port-base": "25166",
                "--gpus": "6,7",
                "--max-num-seqs": "128",
                "--inflight-per-gpu": "16",
            }.items():
                self.assertEqual(cmd[cmd.index(key) + 1], value)
            self.assertEqual(
                json.loads((root / "latest.json").read_text())["total"], 4000
            )
