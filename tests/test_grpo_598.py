"""Offline checks for the final DocScope model evaluation queue."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluations/direct_qa"))
import run_grpo_598 as q


class QueueTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(
            patch.multiple(
                q,
                QUEUE=self.root / "queue",
                BASE=self.root / "base",
                FULL=[self.root / "first", self.root / "second"],
                LORA=self.root / "lora",
            )
        )

    def test_losing_launcher_does_not_trigger_or_block_evaluation(self):
        first, duplicate = q.FULL
        q.atomic(
            duplicate / "summary.json",
            {"status": "failed", "reason": "BlockingIOError"},
        )
        ckpt = first / "trainer/checkpoint-296"
        q.atomic(ckpt / "trainer_state.json", {"global_step": 296})
        q.atomic(first / "plan.json", {"checkpoint": str(ckpt)})
        self.assertEqual(q.training_status("full")["status"], "waiting")
        q.atomic(
            first / "summary.json",
            {
                "status": "ok",
                "steps": 296,
                "checkpoint": str(ckpt),
                "changed_sync_pairs": 150,
            },
        )
        self.assertEqual(
            q.training_status("full"), {"status": "ready", "checkpoint": str(ckpt)}
        )
        q.atomic(ckpt / "trainer_state.json", {"global_step": 222})
        with self.assertRaisesRegex(ValueError, "Invalid step"):
            q.training_status("full")

    def test_lora_requires_final_hash(self):
        ckpt = q.LORA / "D2/trainer/checkpoint-296"
        q.atomic(ckpt / "trainer_state.json", {"global_step": 296})
        adapter = ckpt / "adapter_model.safetensors"
        adapter.write_bytes(b"demo")
        self.assertEqual(q.training_status("lora")["status"], "waiting")
        q.atomic(
            q.LORA / "summary.json",
            {
                "D2": {
                    "status": "ok",
                    "steps": 296,
                    "adapters": [
                        {"step": 296, "checkpoint": str(ckpt), "sha256": q.sha(adapter)}
                    ],
                }
            },
        )
        self.assertEqual(q.training_status("lora")["checkpoint"], str(ckpt))
        adapter.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "adapter"):
            q.training_status("lora")

    def test_shared_merge_survives_temporary_directory(self):
        def model(path, value):
            path.mkdir()
            save_file(
                {"layer.weight": np.full((2, 2), value, dtype=np.float32)},
                str(path / "model-1.safetensors"),
            )
            q.atomic(
                path / "model.safetensors.index.json",
                {"weight_map": {"layer.weight": "model-1.safetensors"}},
            )

        model(q.BASE, 0)
        q.atomic(q.BASE / "config.json", {"base": True})
        with (
            patch.object(q.gold, "checkpoints", return_value={"lora": {"pairs": 1}}),
            patch.object(
                q.gold,
                "merge_adapter",
                side_effect=lambda base, ckpt, dest, count: model(dest, 1),
            ) as merge,
        ):
            view, _ = q.policy("lora", q.LORA)
            self.assertTrue((view / "config.json").is_symlink())
            self.assertFalse((view / "model-1.safetensors").is_symlink())
            self.assertNotEqual(
                q.sha(view / "model-1.safetensors"),
                q.sha(q.BASE / "model-1.safetensors"),
            )
            q.policy("lora", q.LORA)
            merge.assert_called_once()

    def test_waits_for_both_then_runs_four_distinct_jobs(self):
        args = SimpleNamespace(as_ready=False, wait_hours=2, tunnel="http://localhost")
        ready = {"status": "ready"}
        launched = []

        def start(task, _):
            launched.append(task)
            q.atomic(
                q.QUEUE / f"{task}.json",
                {"metrics": {"total": 859 if task.endswith("agent") else 838}},
            )
            return Mock(**{"poll.return_value": 0})

        with (
            patch.object(
                q, "training_status", side_effect=[ready, {"status": "waiting"}, ready]
            ),
            patch.object(q, "start", side_effect=start),
            patch.object(
                q.time,
                "sleep",
                side_effect=lambda _: self.assertIn(len(launched), (0, 4)),
            ),
        ):
            self.assertEqual(q.supervise(args), 0)
        self.assertCountEqual(launched, q.TASKS)
        self.assertEqual(
            sorted(i for ids, _ in q.TASKS.values() for i in ids), list(range(8))
        )
        self.assertEqual(len(q.read(q.QUEUE / "summary.json")["evaluations"]), 4)

    def test_failed_training_is_isolated(self):
        args = SimpleNamespace(as_ready=False, wait_hours=2, tunnel="http://localhost")
        with (
            patch.object(
                q,
                "training_status",
                side_effect=[{"status": "failed"}, {"status": "ready"}],
            ),
            patch.object(
                q, "start", return_value=Mock(**{"poll.return_value": 1})
            ) as start,
            patch.object(q.time, "sleep"),
        ):
            self.assertEqual(q.supervise(args), 1)
        self.assertEqual(
            [c.args[0] for c in start.call_args_list], ["full_gold", "full_agent"]
        )
