"""CPU checks for the four-GPU Full-LLM smoke launcher."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from . import full_zero3 as smoke
from .docscope_zero3_probe import check_event, parameter_counts, weight_samples


def options():
    return smoke.options(["--gpus", "4", "5", "6", "7"])


class FullZero3Test(unittest.TestCase):
    def test_full_schedule_and_smoke_gate(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(smoke.bench, "prepare") as prepare,
        ):
            root = Path(tmp)
            prepare.return_value = {
                key: key
                for key in ("source_sha", "reward_sha", "protocol_sha", "prompt_sha")
            }
            plan = smoke.make_plan(
                root, root / "trainer", options().gpus, full_run=True
            )
            prepare.assert_called_once_with(root, train_zero2=True)
            self.assertEqual(plan["steps"], 296)
            self.assertEqual(plan["batch"] * plan["steps"], 4736)
            self.assertTrue(plan["checkpoint"].endswith("/checkpoint-296"))
            flags = plan["train"]
            for flag in ("--max_steps", "--save_steps"):
                self.assertEqual(flags[flags.index(flag) + 1], "296")
            self.assertEqual(flags[flags.index("--model") + 1], str(smoke.train.BASE))
            self.assertNotIn("--resume_from_checkpoint", flags)
            previous = {**plan, "steps": 5, "dry_run": False}
            smoke.atomic(root / "plan.json", previous)
            smoke.wait_for_smoke(root, plan, dry_run=True)

            def finish(_):
                smoke.atomic(
                    root / "summary.json",
                    {"status": "ok", "steps": 5, "changed_sync_pairs": 2},
                )

            with patch.object(smoke.time, "sleep", side_effect=finish) as wait:
                smoke.wait_for_smoke(root, plan)
                wait.assert_called_once()
            smoke.atomic(root / "summary.json", {"status": "failed"})
            with self.assertRaisesRegex(RuntimeError, "did not pass"):
                smoke.wait_for_smoke(root, plan)
            with self.assertRaisesRegex(ValueError, "same GPUs"):
                smoke.wait_for_smoke(root, {**plan, "gpus": [0, 1, 2, 3]})
            with self.assertRaisesRegex(ValueError, "settings differ"):
                smoke.wait_for_smoke(root, {**plan, "ds_sha": "changed"})

    @unittest.skipUnless(
        find_spec("deepspeed"), "Use the dedicated DeepSpeed environment"
    )
    def test_plan(self):
        from deepspeed.runtime.zero.config import DeepSpeedZeroConfig
        from swift.arguments import RLHFArguments
        from swift.rlhf_trainers.args_mixin import RolloutTrainerArgumentsMixin
        from transformers import HfArgumentParser

        with (
            TemporaryDirectory() as tmp,
            patch.object(smoke, "prepare", return_value={}),
        ):
            root = Path(tmp)
            cmd = smoke.make_plan(root, root / "trainer", options().gpus)["train"]
            self.assertIn("--nproc-per-node=4", cmd)
            c, rest = HfArgumentParser(RLHFArguments).parse_known_args(
                cmd[cmd.index("swift.cli.rlhf") + 1 :]
            )
            self.assertEqual(rest, [])
            c.world_size = 4
            c.use_ray = False
            RolloutTrainerArgumentsMixin._init_generation_batch_params(c)
            RLHFArguments._init_deepspeed(c)
            self.assertTrue(c.deepspeed["zero_force_ds_cpu_optimizer"])
            # Swift resolves 'auto' bucket sizes using model dimensions at runtime.
            zero = DeepSpeedZeroConfig(
                **{
                    k: v
                    for k, v in c.deepspeed["zero_optimization"].items()
                    if v != "auto"
                }
            )
            self.assertEqual(zero.stage, 3)
            self.assertEqual(zero.offload_optimizer.device, "cpu")
            self.assertEqual(zero.offload_param.device, "none")
            self.assertTrue(zero.gather_16bit_weights_on_model_save)
            self.assertFalse(c.fsdp or c.offload_model or c.offload_optimizer)
            self.assertEqual(
                (c.tuner_type, c.vllm_mode, c.sleep_level), ("full", "colocate", 2)
            )
            self.assertEqual(
                (c.max_steps, c.save_steps, c.save_strategy), (5, 5, "steps")
            )
            self.assertTrue(c.save_only_model and c.gradient_checkpointing)
            self.assertEqual(
                json.loads(c.gradient_checkpointing_kwargs), {"use_reentrant": False}
            )
            self.assertTrue(c.freeze_vit and c.freeze_aligner)
            self.assertFalse(
                c.freeze_llm
                or c.async_generate
                or c.dynamic_sample
                or c.train_dataloader_shuffle
            )
            self.assertEqual(
                (c.num_generations, c.generation_batch_size, c.steps_per_generation),
                (4, 16, 4),
            )
            self.assertEqual(
                (c.per_device_train_batch_size, c.gradient_accumulation_steps), (1, 4)
            )
            self.assertEqual(
                (c.max_length, c.max_completion_length, c.vllm_max_model_len),
                (9216, 1024, 10240),
            )
            self.assertEqual(
                (c.vllm_max_num_seqs, c.vllm_gpu_memory_utilization), (4, 0.53)
            )
            self.assertEqual(c.callbacks, ["docscope_zero3_probe"])
            self.assertEqual(c.reward_funcs, ["docscope_quantity_v2"])

    def test_scopes(self):
        vision = SimpleNamespace(
            requires_grad=False, ds_numel=456010480, numel=lambda: 0
        )
        language = SimpleNamespace(
            requires_grad=True, ds_numel=8953803264, numel=lambda: 0
        )
        model = SimpleNamespace(
            named_parameters=lambda: [
                ("model.visual.merger.weight", vision),
                ("model.language_model.layers.0", language),
            ]
        )
        self.assertEqual(parameter_counts(model)["trainable"], 8953803264)
        vision.requires_grad = True
        with self.assertRaisesRegex(RuntimeError, "freeze"):
            parameter_counts(model)

    def test_samples(self):
        tensors = {
            f"layers.{i}.mlp.down_proj.weight": torch.zeros(
                33, 67, dtype=torch.bfloat16
            )
            for i in (0, 1, 16, 31)
        }
        source = weight_samples(
            ("model.language_model." + k, v) for k, v in tensors.items()
        )

        def current():
            return weight_samples(
                ("language_model.model." + k, v) for k, v in tensors.items()
            )

        self.assertEqual(len(source), 3)
        self.assertEqual(current(), source)
        tensors["layers.16.mlp.down_proj.weight"][17, 29] = 1
        self.assertNotEqual(current(), source)

    def test_step_guards(self):
        ranks = [
            {
                "rank": i,
                "sync_count": 1,
                "engine_steps": 2,
                "skipped_steps": 0,
                "grad_norm": 1.0,
                "weights": {"a": "1", "b": "2", "c": "3"},
                "rows": [4 + i] * 4,
                "rewards": [1, 1, 0, 0],
                "advantages": [1, 1, -1, -1],
            }
            for i in range(4)
        ]
        event = {"step": 2, "ranks": ranks}
        check_event(event)
        for change in [
            {"rows": [7] * 4},
            {"skipped_steps": 1},
            {"sync_count": 0},
            {"weights": {}},
            {"grad_norm": 0},
            {"advantages": [0] * 4},
        ]:
            with (
                self.subTest(change=change),
                patch.dict(ranks[2], change),
                self.assertRaises(ValueError),
            ):
                check_event(event)

    def test_preflight_failure_prevents_launch(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(smoke.bench, "reserve"),
            patch.object(
                smoke.psutil,
                "virtual_memory",
                return_value=SimpleNamespace(available=400 * smoke.train.GIB),
            ),
            patch.object(
                smoke.shutil,
                "disk_usage",
                return_value=SimpleNamespace(free=99 * smoke.train.GIB),
            ),
            patch.object(
                smoke.pair,
                "start",
                return_value=Mock(**{"wait.return_value": 1, "poll.return_value": 1}),
            ) as start,
        ):
            root = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "CPUAdam"):
                smoke.execute(root, root / "export", options(), {})
            self.assertEqual(start.call_count, 1)
            self.assertEqual(start.call_args.args[1], [])


if __name__ == "__main__":
    unittest.main()
