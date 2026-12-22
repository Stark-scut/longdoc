"""Offline launch, Judge and checkpoint contract tests. No live endpoints or GPUs."""

import json
import os
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx

from . import full_llm as llm
from . import hybrid_reward as reward
from .hybrid_pair import read


class FullLLMTest(unittest.TestCase):
    flags = ("--gpus", "1", "2", "3", "4", "6", "7")

    def test_frozen_guard(self):
        from .docscope_hybrid_plugin import FullLLMMonitor

        trainer = MagicMock()
        trainer.accelerator.process_index = 0
        trainer.accelerator.state.fsdp_plugin.state_dict_type.name = "FULL_STATE_DICT"
        llm_param = SimpleNamespace(requires_grad=True, numel=lambda: 100)
        proj = SimpleNamespace(requires_grad=False, numel=lambda: 2)
        trainer.accelerator.unwrap_model.return_value.named_parameters.return_value = [
            ("model.language_model.layers.0.q.weight", llm_param),
            ("model.visual.merger.weight", proj),
        ]
        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(output_dir=tmp, save_only_model=True)
            state = SimpleNamespace(global_step=1)
            cb = FullLLMMonitor(args, trainer)
            cb.on_train_begin(args, state, None)
            cb.on_step_begin(args, state, None)
            trainer._server_rollout()
            cb.on_step_end(args, state, None)
            self.assertIn("_server_rollout", read(cb.path)["host_s"])
            proj.requires_grad = True
            with self.assertRaises(RuntimeError):
                cb.on_train_begin(args, state, None)

    def test_saved_weights(self):
        import torch
        from safetensors.torch import save_file

        from agent.logging import atomic

        with TemporaryDirectory() as tmp, patch.object(llm.train, "BASE", Path(tmp)):
            root = Path(tmp)
            ckpt = root / "checkpoint-94"
            atomic(
                ckpt / "trainer_state.json",
                {"global_step": 94, "log_history": [{"grad_norm": 1}]},
            )
            tensors = {
                k: torch.ones(1, dtype=torch.bfloat16, device="cpu")
                for k in (
                    "model.language_model.layers.0.mlp.weight",
                    "model.visual.blocks.0.weight",
                    "model.visual.merger.bias",
                )
            }
            atomic(
                root / "model.safetensors.index.json",
                {"weight_map": dict.fromkeys(tensors, "model.safetensors")},
            )
            save_file(tensors, str(root / "model.safetensors"))
            tensors = {k: v.float() for k, v in tensors.items()}
            tensors["model.language_model.layers.0.mlp.weight"] += 1
            save_file(tensors, str(ckpt / "model.safetensors"))
            llm.train.verify(root, "full_llm", 94)
            tensors["model.visual.merger.bias"] += 1
            save_file(tensors, str(ckpt / "model.safetensors"))
            with self.assertRaisesRegex(ValueError, "Frozen parameter"):
                llm.train.verify(root, "full_llm", 94)

    def test_plans(self):
        for smoke in (False, True):
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                args = llm.arguments(
                    list(self.flags)
                    + (
                        ["--smoke-only", "--safe-rollout", "--cpu-offload"]
                        if smoke
                        else []
                    )
                )
                plan = llm.make_plan(args, root, root / "full_llm", 3 if smoke else 94)
                self.assertEqual(
                    plan["devices"], {"train": [1, 2, 3, 4], "rollout": [6, 7]}
                )
                cmd = plan["commands"]["train"]
                rollout = plan["commands"]["rollout"]
                for flag, value in {
                    "--freeze_llm": "false",
                    "--freeze_vit": "true",
                    "--freeze_aligner": "true",
                    "--save_strategy": "no" if smoke else "steps",
                    "--save_only_model": "true",
                    "--save_steps": str(plan["steps"]),
                    "--max_steps": str(plan["steps"]),
                    "--vllm_mode": "server",
                    "--sleep_level": "0",
                    "--num_generations": "4",
                    "--generation_batch_size": "16",
                    "--gradient_accumulation_steps": "4",
                    "--callbacks": "docscope_full_llm",
                }.items():
                    self.assertEqual(cmd.count(flag), 1)
                    self.assertEqual(cmd[cmd.index(flag) + 1], value)
                self.assertNotIn("docscope_export", cmd)
                self.assertNotIn("--resume_from_checkpoint", cmd)
                cfg = read(root / "fsdp.json")
                self.assertEqual(
                    cfg["fsdp_config"]["state_dict_type"], "FULL_STATE_DICT"
                )
                self.assertEqual("offload" in cfg["fsdp"], smoke)
                self.assertEqual(cfg["fsdp_config"]["cpu_offload"], smoke)
                self.assertEqual(
                    rollout[rollout.index("--vllm_data_parallel_size") + 1], "2"
                )
                self.assertEqual(
                    rollout[rollout.index("--vllm_enable_prefix_caching") + 1],
                    str(not smoke).lower(),
                )

    def test_judge(self):
        def handle(r):
            if r.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "docscope-judge"}]})
            self.assertEqual(r.url.path, "/v1/chat/completions")
            data = json.loads(r.content)
            result = {
                "consistent": "five" not in data["messages"][0]["content"],
                "reason": "test",
            }
            choice = {
                "finish_reason": "stop",
                "message": {"content": json.dumps(result)},
            }
            return httpx.Response(200, json={"choices": [choice]})

        with httpx.Client(transport=httpx.MockTransport(handle)) as client:
            llm.check_judge(client, "http://test/v1")

    def test_tunnel_outage(self):
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, DOCSCOPE_REMOTE_JUDGE="1"),
            patch.object(reward.time, "sleep"),
            patch.object(
                reward, "request", side_effect=httpx.ConnectError("down")
            ) as send,
        ):
            cache = Path(tmp)
            (cache / "failures").mkdir()
            self.assertEqual(
                reward.judge(None, "http://test", cache, "qid", "prompt"),
                (None, "judge_unreachable"),
            )
            self.assertEqual(send.call_count, 4)
            self.assertFalse((cache / "qid.json").exists())

    def test_external_resources_and_final_only(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            folder = root / "full_llm"
            args = llm.arguments(self.flags)
            plan = llm.make_plan(args, root, folder, 94)
            stack.enter_context(patch.dict(os.environ))
            for name in ("check_judge", "wait_rollout"):
                stack.enter_context(patch.object(llm, name))
            stack.enter_context(
                patch.object(
                    llm.shutil, "disk_usage", return_value=SimpleNamespace(free=2**40)
                )
            )
            stack.enter_context(patch.object(llm.full_retry, "copy_cache"))
            stack.enter_context(patch.object(llm.pair, "OUT", root))
            stack.enter_context(patch.object(llm.launcher, "check_gpus"))
            stack.enter_context(
                patch.object(llm.launcher, "port_available", return_value=True)
            )
            stop = stack.enter_context(patch.object(llm.launcher, "stop_groups"))
            start = stack.enter_context(
                patch.object(llm.pair, "start", side_effect=["server", "trainer"])
            )
            stack.enter_context(
                patch.object(
                    llm.pair,
                    "audit",
                    return_value={"nonzero_gradient_steps": 60, "zeroed_groups": 0},
                )
            )
            stack.enter_context(
                patch.object(
                    llm,
                    "monitor",
                    side_effect=lambda *_: (folder / "checkpoint-94").mkdir(),
                )
            )
            llm.run(args, root, folder, plan)
            self.assertEqual(start.call_count, 2)
            self.assertEqual(start.call_args.kwargs["DOCSCOPE_JUDGE"], args.judge_url)
            self.assertEqual(stop.call_args.args[0], ["trainer", "server"])
            self.assertTrue((root / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
