"""CPU checks for the Full-only launcher and checkpoint selection."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from agent.logging import atomic, read, sha

from . import full_retry as retry
from . import hybrid_pair as pair


class FullRetryTest(unittest.TestCase):
    def test_resume(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            previous = source / "full"
            atomic(source / "train_b16/plan.json", {"steps": 94, "folders": {"full": str(previous)}})
            for n in (20, 40):
                folder = previous / f"checkpoint-{n}"
                atomic(folder / "trainer_state.json", {"global_step": n, "max_steps": 94})
                for filename in ["scheduler.pt"] + [f"rng_state_{r}.pth" for r in range(4)]:
                    (folder / filename).write_bytes(b"state")
                for name in ("pytorch_model_fsdp_0", "optimizer_0"):
                    (folder / name).mkdir()
                    (folder / name / ".metadata").write_bytes(b"metadata")
                    for rank in range(4):
                        (folder / name / f"__{rank}_0.distcp").write_bytes(b"shard")
            (folder / "optimizer_0/__3_0.distcp").write_bytes(b"")
            chosen = retry.latest_checkpoint(source, 16)
            self.assertEqual(chosen.name, "checkpoint-20")
            new = source / "new"
            new.mkdir()
            for name in ("rewards.jsonl", "completions.jsonl", "logging.jsonl"):
                (previous / name).write_text(
                    "".join(
                        json.dumps({"step": i, "global_step/max_steps": f"{i + 1}/94"}) + "\n"
                        for i in range(41)
                    )
                    + '{"broken":'
                )
            retry.copy_prefix(chosen, new)
            self.assertEqual(len((new / "rewards.jsonl").read_text().splitlines()), 20)
            self.assertEqual(len((previous / "rewards.jsonl").read_text().splitlines()), 42)
            cmd = retry.configure(pair.train_command("full", Path("input"), new, 94, 16), source, 20, chosen)
            self.assertEqual(cmd[cmd.index("--resume_from_checkpoint") + 1], str(chosen))
            (chosen / "rng_state_1.pth").unlink()
            with self.assertRaises(ValueError):
                retry.latest_checkpoint(source, 16)

    def test_devices_and_flags(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "fixed.jsonl"
            dataset.write_text("test")
            devices = {"full": [0, 1, 3, 5], "judge": [4]}
            with (
                patch.object(pair.launcher, "check_gpus") as check,
                patch.object(pair.launcher, "stop_groups"),
                patch.object(
                    pair, "start", return_value=SimpleNamespace(poll=lambda: 0, returncode=0)
                ) as start,
                patch.object(pair, "gpu_sample", return_value={i: [100, 60] for i in [0, 1, 3, 4, 5]}),
                patch.object(pair, "audit", return_value={"matched_schedule": True, "mixed_groups": 1}),
            ):
                self.assertTrue(
                    pair.run_pair(
                        root,
                        root / "remote",
                        SimpleNamespace(poll=lambda: None),
                        "http://localhost",
                        16,
                        False,
                        {"rows": 376, "sha256": sha(dataset)},
                        devices=devices,
                    )
                )
            check.assert_called_once_with(devices["full"])
            self.assertEqual(start.call_count, 1)
            self.assertEqual(start.call_args.args[1], devices["full"])
            plan = read(root / "train_b16/plan.json")
            self.assertEqual(list(plan["commands"]), ["full"])
            cmd = plan["commands"]["full"]
            for k, v in {
                "--save_steps": "20",
                "--max_steps": "94",
                "--save_only_model": "false",
                "--save_total_limit": "2",
                "--callbacks": "docscope_export",
                "--generation_batch_size": "16",
                "--gradient_accumulation_steps": "4",
                "--num_generations": "4",
            }.items():
                self.assertEqual(cmd[cmd.index(k) + 1], v)
            self.assertNotIn("--resume_from_checkpoint", cmd)

    def test_callback(self):
        from accelerate import FullyShardedDataParallelPlugin

        from .docscope_hybrid_plugin import DocScopeExport

        plugin = FullyShardedDataParallelPlugin(fsdp_version=2, state_dict_type="SHARDED_STATE_DICT")
        trainer = SimpleNamespace(accelerator=SimpleNamespace(state=SimpleNamespace(fsdp_plugin=plugin)))
        args = SimpleNamespace(save_only_model=False)
        state = SimpleNamespace(global_step=20, max_steps=94)
        ctrl = SimpleNamespace(should_save=False)
        cb = DocScopeExport(args, trainer)
        cb.on_train_begin(args, state, ctrl)
        cb.on_step_end(args, state, ctrl)
        self.assertFalse(args.save_only_model)
        self.assertEqual(plugin.state_dict_type.name, "SHARDED_STATE_DICT")
        state.global_step = 94
        cb.on_step_end(args, state, ctrl)
        self.assertTrue(args.save_only_model and ctrl.should_save)
        self.assertEqual(plugin.state_dict_type.name, "FULL_STATE_DICT")
        self.assertTrue(plugin.state_dict_config.rank0_only)
