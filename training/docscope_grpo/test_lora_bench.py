"""CPU tests for scheduling, failure detection and the local performance report."""

import copy
import importlib.util
import json
import os
import subprocess
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from . import lora_bench as bench


def record(step, batch, world):
    n = batch // world
    ranks = []
    for rank in range(world):
        # Only the last group has reward variation.
        indices = [((step - 1) * batch + rank * n + j) // 4 for j in range(n)]
        rewards = [int(rank * n + j == batch - 1) for j in range(n)]
        adv = [
            (-0.5, -0.5, -0.5, 1.5)[j % 4] if j >= batch - 4 else 0
            for j in range(rank * n, rank * n + n)
        ]
        ranks.append(
            {
                "rank": rank,
                "grad_sha": "grad",
                "before": str(step - 1),
                "after": str(step),
                "grad_norm": 1.0,
                "rows": indices,
                "rewards": rewards,
                "advantages": adv,
                "sync_count": 1,
                "host_s": {"_move_model_to_vllm": 0.8},
            }
        )
    return {"step": step, "wall_s": 10, "end": step * 10, "ranks": ranks}


class BenchTest(unittest.TestCase):
    def test_sync_plans(self):
        from swift.arguments import RLHFArguments
        from swift.rlhf_trainers.args_mixin import RolloutTrainerArgumentsMixin
        from transformers import HfArgumentParser

        a = bench.options(["--sync-test", "--gpus", "4", "5", "6", "7"])
        self.assertEqual(a.cases, ["D2"])
        for case in bench.SYNC_CASES:
            plan = bench.plan(case, Path("/tmp"), a)
            self.assertEqual((plan["train"], plan["rollout"]), ([4, 5], [6, 7]))
            self.assertEqual(plan["steps"], 5)
            self.assertEqual(plan["groups"], 20)
            cmd = plan["commands"]["train"]
            conf, rest = HfArgumentParser(RLHFArguments).parse_known_args(
                cmd[cmd.index("swift.cli.rlhf") + 1 :]
            )
            self.assertEqual(rest, [])
            conf.world_size = 2
            RolloutTrainerArgumentsMixin._init_generation_batch_params(conf)
            self.assertEqual(conf.callbacks, ["docscope_sync_probe"])
            self.assertEqual(conf.deepspeed, "zero2" if case == "D2" else None)
            if case == "D2":
                self.assertEqual(
                    json.loads(conf.gradient_checkpointing_kwargs),
                    {"use_reentrant": False},
                )
            self.assertEqual(conf.gradient_checkpointing, case != "D1")
            self.assertEqual(conf.max_steps, 5)
            self.assertEqual(conf.save_strategy, "no")
            self.assertEqual(conf.vllm_mode, "server")
            self.assertFalse(conf.offload_model or conf.offload_optimizer)
            self.assertEqual(conf.steps_per_generation, 8)
            self.assertEqual(conf.gradient_accumulation_steps, 8)
            self.assertEqual(conf.num_generations, 4)

    def test_zero2_report(self):
        a = bench.options(["--sync-test", "--gpus", "0", "1", "2", "3"])
        events = [record(s, 16, 2) for s in range(1, 6)]
        for e in events:
            for r in e["ranks"]:
                r.update(
                    backend="zero2",
                    engine_steps=e["step"],
                    skipped_steps=0,
                    gc=True,
                    relative_error=0.002,
                    local_sample_norm=r["rank"],
                    reference_norm=0.5,
                )
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            plan = bench.plan("D2", path, a)
            bench.jsonl(path / "trainer/probe.jsonl", events)
            bench.jsonl(
                path / "trainer/logging.jsonl",
                [
                    {
                        "loss": 0,
                        "reward": 0.5,
                        "grad_norm": 1.0,
                        "completions/mean_length": 72,
                    }
                ]
                * 5,
            )
            bench.jsonl(path / "resources.jsonl", [])
            result = bench.summarize(path, plan, 90)
            self.assertEqual(result["single_active_rank_steps"], 5)
            self.assertEqual(result["steady"]["steps"], 3)
            single = bench.summarize(path, {**plan, "rollout": [2]}, 90)
            self.assertEqual(single["gpu_hours"], 90 * 3 / 3600)
            self.assertAlmostEqual(
                single["steady"]["gpu_hours_per_1k"],
                result["steady"]["gpu_hours_per_1k"] * 0.75,
            )
        for key, value in [
            ("engine_steps", 2),
            ("skipped_steps", 1),
            ("relative_error", 1.0),
            ("grad_norm", 1.1),
            ("after", "bad"),
        ]:
            bad = copy.deepcopy(events[0])
            bad["ranks"][1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.check_step(bad, 16, 2)

    @unittest.skipUnless(importlib.util.find_spec("deepspeed"), "Requires the new venv")
    def test_zero2_probe_before_engine_step(self):
        from unittest.mock import MagicMock

        import torch
        from deepspeed import DeepSpeedEngine

        from . import docscope_lora_probe as probe

        # Simulate a local gradient of zero with all signal on another rank.
        p = torch.nn.Parameter(torch.tensor([2.0, 3.0]))
        model = MagicMock(spec=DeepSpeedEngine)
        model.module = SimpleNamespace(is_gradient_checkpointing=True)
        model.optimizer = SimpleNamespace(cpu_offload=False)
        model.zero_optimization_stage.return_value = model.dp_world_size = 2
        model.train_batch_size.return_value = 16
        model.gradient_accumulation_steps.return_value = 8
        model.is_gradient_accumulation_boundary.return_value = True
        model.get_global_grad_norm.return_value = 5.0
        model.global_steps = model.skipped_steps = 0
        model.named_parameters.return_value = [
            ("module.language_model.lora_B.weight", p)
        ]
        trainer = MagicMock(model_wrapped=model)
        args = SimpleNamespace(
            deepspeed={"zero_optimization": {"stage": 2}},
            max_grad_norm=1.0,
            gradient_accumulation_steps=8,
            generation_batch_size=16,
        )

        def update():
            self.assertIsNotNone(cb.pre_clip)
            self.assertEqual(p.grad.norm().item(), 0.0)
            model.global_steps += 1
            p.grad = None
            with torch.no_grad():
                p.add_(-0.01)

        model.step = update
        with (
            TemporaryDirectory() as tmp,
            patch.object(probe, "EXPECTED_PARAMS", 2),
            patch.object(probe.dist, "get_rank", return_value=0),
            patch.object(probe.dist, "get_world_size", return_value=2),
            patch.object(
                probe.dist,
                "all_reduce",
                side_effect=lambda x: x.add_(torch.tensor([6.0, 8.0])),
            ),
            patch(
                "deepspeed.utils.safe_get_full_grad",
                return_value=torch.tensor([3.0, 4.0]),
            ),
        ):
            args.output_dir = tmp
            cb = probe.SyncProbe(args, trainer)
            cb.on_train_begin(args, None, None)
            cb.on_step_begin(args, None, None)
            (p.sum() * 0).backward()
            model.step()
            self.assertEqual(cb.local["local_sample_norm"], 0)
            self.assertEqual(cb.local["reference_norm"], 5)
            self.assertEqual(cb.local["relative_error"], 0)
            self.assertEqual(cb.local["engine_steps"], 1)
            self.assertEqual(cb.norm, 5)
            cb.on_train_end(args, None, None)
            self.assertIs(model.step, update)

    def test_plans(self):
        from swift.arguments import RLHFArguments, RolloutArguments
        from swift.rlhf_trainers.args_mixin import RolloutTrainerArgumentsMixin
        from transformers import HfArgumentParser

        opts = bench.options(["--gpus", "4", "5", "6", "7"])
        for case, (world, batch) in bench.CONFIG.items():
            p = bench.plan(case, Path("/tmp"), opts)
            self.assertEqual(p["train"] + p["rollout"], [4, 5, 6, 7])
            cmd = p["commands"]["train"]
            flags = cmd[cmd.index("swift.cli.rlhf") + 1 :]
            parser = HfArgumentParser(RLHFArguments)
            conf, rest = parser.parse_known_args(flags)
            self.assertEqual(rest, [])
            conf.world_size = world
            RolloutTrainerArgumentsMixin._init_generation_batch_params(conf)
            self.assertEqual(conf.num_generations, 4)
            self.assertEqual(conf.steps_per_generation, batch // world)
            self.assertEqual(conf.gradient_accumulation_steps, batch // world)
            self.assertEqual(conf.max_steps, 20)
            self.assertTrue(
                conf.freeze_aligner and conf.freeze_vit and not conf.freeze_llm
            )
            self.assertEqual(conf.reward_funcs, ["docscope_quantity_v2"])
            self.assertEqual(conf.save_strategy, "no")
            self.assertFalse(
                conf.dynamic_sample or conf.async_generate or conf.vllm_enable_lora
            )
            self.assertEqual(conf.offload_model, case != "L2")
            self.assertEqual(conf.offload_optimizer, case != "L2")
            if case == "L2":
                server = p["commands"]["rollout"]
                engine, rest = HfArgumentParser(RolloutArguments).parse_known_args(
                    server[server.index("swift.cli.rollout") + 1 :]
                )
                self.assertEqual(rest, [])
                self.assertEqual(conf.vllm_mode, "server")
                self.assertEqual(engine.vllm_max_model_len, 10240)
                self.assertEqual(engine.vllm_tensor_parallel_size, 1)
                self.assertEqual(engine.vllm_data_parallel_size, 2)
                self.assertEqual(engine.vllm_max_num_seqs, 8)
                self.assertEqual(engine.host, "127.0.0.1")
            else:
                self.assertEqual(conf.vllm_mode, "colocate")
                self.assertNotIn("rollout", p["commands"])

    def test_three_gpu_reservation_and_health(self):
        a = bench.options(["--train-zero2", "--gpus", "0", "1", "2"])
        with (
            TemporaryDirectory() as tmp,
            ExitStack() as stack,
            patch.dict(os.environ),
            patch.object(bench.pair, "OUT", Path(tmp)),
            patch.object(bench.launcher, "check_gpus") as check,
            patch("training.docscope_grpo.full_llm.httpx.Client") as client,
        ):
            bench.reserve(stack, a)
            self.assertEqual(check.call_args_list, [call([0]), call([1]), call([2])])
            http = client.return_value.__enter__.return_value
            http.get.return_value.is_success = True
            http.get.return_value.raise_for_status.return_value.json.return_value = {
                "world_size": 1
            }
            http.post.return_value.raise_for_status.return_value.json.return_value = {
                "enable_lora": False,
                "engine_type": "LLMEngine",
            }
            server = Mock()
            server.poll.return_value = None
            bench.wait_rollout(server, a.port, expected_world_size=1)
            with self.assertRaisesRegex(RuntimeError, "Unexpected rollout"):
                bench.wait_rollout(server, a.port, expected_world_size=2)

    def test_select(self):
        success = SimpleNamespace(
            returncode=0, stdout="".join(f"{i}, NVIDIA RTX A6000\n" for i in range(6))
        )
        with (
            TemporaryDirectory() as tmp,
            ExitStack() as stack,
            patch.dict(os.environ),
            patch.object(bench.pair, "OUT", Path(tmp)),
            patch.object(bench.subprocess, "run", return_value=success),
            patch.object(
                bench.launcher,
                "check_gpus",
                side_effect=[
                    bench.launcher.GPUOccupied("busy"),
                    None,
                    None,
                    None,
                    None,
                ],
            ),
        ):
            a = bench.options(["--auto"])
            bench.reserve(stack, a)
            self.assertEqual(a.gpus, [1, 2, 3, 4])

    def test_select_not_enough(self):
        with (
            TemporaryDirectory() as tmp,
            ExitStack() as stack,
            patch.dict(os.environ),
            patch.object(bench.pair, "OUT", Path(tmp)),
            patch.object(
                bench.subprocess,
                "run",
                return_value=SimpleNamespace(
                    returncode=0, stdout="0, NVIDIA RTX A6000\n"
                ),
            ),
            patch.object(bench.launcher, "check_gpus"),
            self.assertRaisesRegex(RuntimeError, "fewer"),
        ):
            bench.reserve(stack, bench.options(["--auto"]))

    def test_failures(self):
        base = record(1, 16, 2)
        self.assertEqual(bench.check_step(base, 16, 2), 1)
        for key, val in [
            ("before", "bad"),
            ("after", "bad"),
            ("grad_sha", "bad"),
            ("rows", [3] * 8),
            ("grad_norm", float("nan")),
            ("grad_norm", 0),
            ("sync_count", 0),
            ("advantages", [0] * 8),
        ]:
            e = copy.deepcopy(base)
            e["ranks"][1][key] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.check_step(e, 16, 2)

    def test_report(self):
        for label, (world, batch) in bench.CONFIG.items():
            with TemporaryDirectory() as tmp:
                path = Path(tmp)
                folder = path / "trainer"
                events = [record(s, batch, world) for s in range(1, 21)]
                logs = [
                    {
                        "grad_norm": 1,
                        "loss": 0,
                        "reward": 0.5,
                        "completions/mean_length": 100,
                    }
                ] * 20
                bench.jsonl(folder / "probe.jsonl", events)
                bench.jsonl(folder / "logging.jsonl", logs)
                bench.jsonl(
                    path / "resources.jsonl",
                    [{"error": "timeout"}, {"time": 32, "gpu": {"0": [35000, 80]}}],
                )
                plan = bench.plan(
                    label, path, bench.options(["--gpus", "0", "1", "2", "3"])
                )
                result = bench.summarize(path, plan, 230)
                self.assertEqual(result["shared_rows_5_to_20"]["groups"], 16)
                self.assertEqual(result["steady"]["output_tokens_per_s"], batch * 10)
                self.assertEqual(result["steady"]["steps"], 18)
                self.assertEqual(result["gpu"][0]["mean_util_pct"], 80)
                self.assertIsNone(result["gpu"][1]["mean_util_pct"])
                self.assertEqual(
                    result["other_rank_signal_steps"], 0 if world == batch else 20
                )

    def test_launcher_cleanup(self):
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ),
            patch.object(bench.launcher, "check_gpus"),
            patch.object(bench.launcher, "port_available", return_value=True),
            patch.object(bench.pair, "start", side_effect=["server", "trainer"]),
            patch.object(bench, "wait_rollout"),
            patch.object(bench, "monitor", side_effect=TimeoutError),
            patch.object(bench.launcher, "stop_groups") as stop,
        ):
            opts = bench.options(["--gpus", "0", "1", "2", "3"])
            with self.assertRaises(TimeoutError):
                bench.execute(Path(tmp), bench.plan("L2", Path(tmp), opts), opts)
            self.assertEqual(stop.call_args.args[0], ["trainer", "server"])

    def test_rank_digests(self):
        # CPU processes supply independent real autograd snapshots. The positive case
        # computes the same reference gradient on both processes. The negative case
        # uses each rank's local-only loss, simulating a missed reduction.
        script = """
import json,sys,torch
from training.docscope_grpo.docscope_lora_probe import digest
rank=int(sys.argv[1])
def trace(local):
    p=torch.nn.Parameter(torch.tensor([2.,3.]))
    ps=[('language_model.lora_B',p)]
    before=digest(ps)
    factor=float(rank) if local else 0.5
    (p.square().sum()*factor).backward()
    grad=digest(ps,gradients=True)
    with torch.no_grad():
        p.add_(p.grad,alpha=-0.01)
    return {'grad_sha':grad,'before':before,'after':digest(ps),'grad_norm':p.grad.norm().item()}
print(json.dumps([trace(False),trace(True)]))
"""
        children = [
            subprocess.Popen(
                [sys.executable, "-B", "-c", script, str(rank)],
                stdout=subprocess.PIPE,
                text=True,
                env={
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": "",
                    "OMP_NUM_THREADS": "1",
                    "HF_HUB_OFFLINE": "1",
                },
            )
            for rank in range(2)
        ]
        actual = [
            json.loads(proc.communicate(timeout=120)[0].splitlines()[-1])
            for proc in children
        ]
        self.assertTrue(all(c.returncode == 0 for c in children))
        for scenario in (0, 1):
            event = record(1, 16, 2)
            for i in range(2):
                event["ranks"][i].update(actual[i][scenario])
            if scenario == 0:
                self.assertEqual(bench.check_step(event, 16, 2), 1)
            else:
                with self.assertRaisesRegex(ValueError, "grad_sha"):
                    bench.check_step(event, 16, 2)

    def test_callback_order(self):
        from unittest.mock import MagicMock

        import torch

        from . import docscope_lora_probe as probe

        p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        model = MagicMock(spec=torch.nn.parallel.DistributedDataParallel)
        model.named_parameters.return_value = [
            ("model.language_model.layer.lora_B.weight", p)
        ]
        trainer = MagicMock()
        trainer.model_wrapped = model
        trainer._clip_grad_norm = lambda _: torch.nn.utils.clip_grad_norm_([p], 1.0)
        trainer._rewards_per_func = torch.tensor([[0.0], [0.0], [0.0], [1.0]])

        def gather(out, local):
            for i in range(4):
                out[i] = {
                    **local,
                    "rank": i,
                    "advantages": [1.5 if i == 3 else -0.5],
                    "rewards": [float(i == 3)],
                }

        with (
            TemporaryDirectory() as tmp,
            patch.object(probe, "EXPECTED_PARAMS", 2),
            patch.object(probe.dist, "get_rank", return_value=0),
            patch.object(probe.dist, "get_world_size", return_value=4),
            patch.object(probe.dist, "all_gather_object", side_effect=gather),
            patch.object(torch.cuda, "max_memory_allocated", return_value=0),
        ):
            args = SimpleNamespace(
                output_dir=tmp,
                max_grad_norm=1.0,
                gradient_accumulation_steps=1,
                generation_batch_size=4,
            )
            callback = probe.LoRAProbe(args, trainer)
            state = SimpleNamespace(global_step=0)
            callback.on_train_begin(args, state, None)
            callback.on_step_begin(args, state, None)
            trainer._move_model_to_vllm()
            trainer._postprocess_batch(
                [
                    SimpleNamespace(
                        extra={"solution": '{"bench_row":0}'},
                        advantages=torch.tensor(-0.5),
                    )
                ],
                [],
            )
            p.square().sum().backward()
            grad = probe.digest(callback.params, gradients=True)
            trainer._clip_grad_norm(model)
            self.assertNotEqual(grad, probe.digest(callback.params, gradients=True))
            callback.on_pre_optimizer_step(args, state, None)
            with torch.no_grad():
                p.add_(p.grad, alpha=-0.1)
            callback.on_optimizer_step(args, state, None)
            state.global_step += 1
            callback.on_step_end(args, state, None)
            event = json.loads((Path(tmp) / "probe.jsonl").read_text())
            self.assertEqual(event["ranks"][0]["grad_sha"], grad)
            self.assertNotEqual(event["ranks"][0]["before"], event["ranks"][0]["after"])
