"""CPU tests for the Locator-only model view, with tiny local safetensors."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

from agent.logging import atomic, read
from evaluations.agent import locator_rl_model as locator


class LocatorModelTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        base = root / "base"
        self.ckpt = root / "run/trainer/checkpoint-128"
        self.dest = root / "eval/locator"
        self.weights = {}
        self.adapter = {}
        for i in range(248):
            name = f"model.language_model.layers.{i}.mlp.down_proj"
            self.weights[name + ".weight"] = np.zeros((2, 2), dtype=np.float32)
            for part, shape in [("A", (16, 2)), ("B", (2, 16))]:
                self.adapter[f"base_model.model.{name}.lora_{part}.weight"] = np.ones(shape, np.float32)
        self.write_weights(base)
        atomic(base / "config.json", {"model_type": "qwen3_5"})
        atomic(
            self.ckpt / "adapter_config.json",
            {
                "peft_type": "LORA",
                "base_model_name_or_path": str(base),
                "r": 16,
                "lora_alpha": 32,
            },
        )
        save_file(self.adapter, self.ckpt / "adapter_model.safetensors")
        atomic(self.ckpt / "trainer_state.json", {"global_step": 128})
        atomic(self.ckpt / "args.json", {"reward_funcs": ["locator_joint_v1"]})
        atomic(
            root / "run/summary.json",
            {"status": "verified", "steps": 120, "checkpoint": str(self.ckpt)},
        )
        atomic(
            root / "run/run.json",
            {"start": 8, "steps": 128, "reward_mode": "joint_v1", "identity": "run"},
        )
        self.enterContext(patch.object(locator, "BASE", base))
        self.enterContext(patch.object(locator.export, "BASE", base))
        self.enterContext(
            patch.object(
                locator.export.shutil, "disk_usage", return_value=SimpleNamespace(free=32 << 30)
            )
        )
        self.merge = self.enterContext(
            patch.object(
                locator.export.gold,
                "merge_adapter",
                side_effect=lambda _, ckpt, dest, pairs: self.write_weights(dest),
            )
        )

    def write_weights(self, dest):
        filename = "model-00001-of-00001.safetensors"
        dest.mkdir()
        save_file(self.weights, dest / filename)
        atomic(
            dest / "model.safetensors.index.json", {"weight_map": dict.fromkeys(self.weights, filename)}
        )

    def test_dry_run_is_read_only(self):
        source = locator.prepare_locator(self.ckpt, self.dest, dry_run=True)
        self.assertEqual(source["lora"]["pairs"], 248)
        self.assertEqual(source["step"], 128)
        self.assertFalse(self.dest.parent.exists())
        self.merge.assert_not_called()

    def test_published_once_and_detect_changed_cache(self):
        source = locator.prepare_locator(self.ckpt, self.dest, dry_run=False)
        self.assertEqual(source, locator.prepare_locator(self.ckpt, self.dest, dry_run=False))
        self.assertEqual(read(self.dest / "policy.json")["source"], source)
        self.assertTrue((self.dest / "config.json").samefile(locator.BASE / "config.json"))
        self.assertFalse(next(self.dest.glob("*.safetensors")).is_symlink())
        save_file(
            {**self.adapter, next(iter(self.adapter)): np.zeros((16, 2), np.float32)},
            self.ckpt / "adapter_model.safetensors",
        )
        with self.assertRaisesRegex(ValueError, "Stale Locator"):
            locator.prepare_locator(self.ckpt, self.dest, dry_run=True)
        self.merge.assert_called_once()

    def test_reject_wrong_role_and_wrong_shapes(self):
        atomic(self.ckpt / "args.json", {"reward_funcs": ["reasoner"]})
        with self.assertRaisesRegex(ValueError, "Locator checkpoint"):
            locator.prepare_locator(self.ckpt, self.dest, dry_run=True)
        atomic(self.ckpt / "args.json", {"reward_funcs": ["locator_joint_v1"]})
        self.adapter[next(iter(self.adapter))] = np.zeros((1, 1), np.float32)
        save_file(self.adapter, self.ckpt / "adapter_model.safetensors")
        with self.assertRaisesRegex(ValueError, "Invalid adapter shape"):
            locator.prepare_locator(self.ckpt, self.dest, dry_run=False)
        self.merge.assert_not_called()

    def test_merge_failure_does_not_publish(self):
        self.merge.side_effect = RuntimeError("merge failed")
        with self.assertRaisesRegex(RuntimeError, "merge failed"):
            locator.prepare_locator(self.ckpt, self.dest, dry_run=False)
        self.assertFalse(self.dest.exists())
