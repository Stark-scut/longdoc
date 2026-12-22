import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from agent.logging import atomic
from training.locator_grpo import checks, launch
from training.locator_grpo.data import select


class LaunchTest(unittest.TestCase):
    def test_installed_cli(self):
        from swift.arguments import RLHFArguments, RolloutArguments
        from swift.rollout.multi_turn import MultiTurnScheduler
        from transformers import HfArgumentParser

        from training.locator_grpo.locator_rollout import multi_turns
        from training.locator_grpo.locator_train import callbacks_map, orms

        self.assertTrue(issubclass(multi_turns["docscope_locator"], MultiTurnScheduler))
        self.assertIn("locator_f2", orms)
        self.assertIn("locator_probe", callbacks_map)
        _, plan = select()
        commands = launch.commands(Path("/tmp/job"), plan, launch.PORTS, 10, Path("/tmp/checkpoint-2"))

        # Only parse flags. __post_init__ would initialize CUDA, connect to a server and write logs.
        def parse(key, cls, module):
            argv = commands[key]
            return HfArgumentParser(cls).parse_args(argv[argv.index(module) + 1 :])

        r = parse("rollout", RolloutArguments, "swift.cli.rollout")
        t = parse("train", RLHFArguments, "swift.cli.rlhf")
        self.assertTrue(r.vllm_use_async_engine and t.vllm_server_pass_dataset and t.enable_thinking)
        self.assertFalse(t.save_only_model or t.async_generate or r.vllm_enable_lora or t.overlong_filter)
        self.assertEqual(t.resume_from_checkpoint, "/tmp/checkpoint-2")
        self.assertEqual(t.loss_scale, "default")
        self.assertEqual(t.gradient_accumulation_steps * 2, t.generation_batch_size)
        self.assertEqual(r.vllm_data_parallel_size, 1)
        self.assertNotIn("full_211", json.dumps(commands))

        devices = launch.LAYOUTS[6]
        self.assertEqual(devices["train"], [0, 1])
        self.assertEqual(devices["rollout"], [2, 3])
        self.assertEqual(devices["reason"], [4])
        self.assertEqual(devices["search"], devices["index"])
        self.assertEqual(devices["search"], [5])
        four = commands
        commands = launch.commands(
            Path("/tmp/job"), plan, launch.PORTS, 10, Path("/tmp/checkpoint-2"), devices
        )
        r = parse("rollout", RolloutArguments, "swift.cli.rollout")
        self.assertEqual((r.vllm_data_parallel_size, r.vllm_tensor_parallel_size), (2, 1))
        self.assertTrue(r.vllm_use_async_engine)
        self.assertEqual(commands["train"], four["train"])
        self.assertEqual(t.max_length, r.vllm_max_model_len)
        self.assertEqual(t.generation_batch_size, 16)

    def test_six_gpu_readiness_requires_two_rollout_replicas(self):
        run = {"ports": launch.PORTS, "devices": launch.LAYOUTS[6]}
        plan = {"index_id": "test"}
        world = {"world_size": 2}
        responses = {
            "/health/": {},
            "/get_world_size/": world,
            "/get_engine_type/": {
                "engine_type": "AsyncLLMEngine",
                "enable_multi_turn": True,
                "enable_lora": False,
            },
        }
        transport = httpx.MockTransport(lambda req: httpx.Response(200, json=responses[req.url.path]))
        client = httpx.Client
        with patch.object(launch.httpx, "Client", lambda **kw: client(transport=transport, **kw)):
            launch.ready("rollout", run, plan, {})
            world["world_size"] = 1
            with self.assertRaisesRegex(ValueError, "Wrong rollout"):
                launch.ready("rollout", run, plan, {})

    def test_resume_rejects_incomplete_shards_and_wrong_data(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "trainer/checkpoint-2"
            tag = ckpt / "global_step2"
            tag.mkdir(parents=True)
            atomic(root / "run.json", {"identity": "a", "start": 0, "steps": 2, "inputs": {}})
            atomic(ckpt / "trainer_state.json", {"global_step": 2})
            (ckpt / "latest").write_text("global_step2")
            for rel in (
                "adapter_config.json",
                "adapter_model.safetensors",
                "rng_state_0.pth",
                "rng_state_1.pth",
                "global_step2/mp_rank_00_model_states.pt",
                "global_step2/zero0_optim_states.pt",
            ):
                (ckpt / rel).write_text("a")
            (ckpt.parent / "probe.jsonl").write_text(json.dumps({"step": 2, "ranks": [{"after": "ok"}]}))
            with self.assertRaisesRegex(ValueError, "ZeRO"):
                checks.checkpoint(ckpt, "a")
            (tag / "zero1_optim_states.pt").write_text("b")
            with self.assertRaisesRegex(ValueError, "changed"):
                checks.checkpoint(ckpt, "b")
            with patch.object(checks, "check_step"):
                self.assertEqual(checks.checkpoint(ckpt, "a"), (2, "ok"))

    def test_resumed_sample_order(self):
        from training.docscope_grpo.lora_checks import check_step

        ranks = [
            {
                "rank": i,
                "before": "b",
                "after": "a",
                "grad_sha": "g",
                "sync_count": 1,
                "grad_norm": 1.0,
                "advantages": [-1, 1, -1, 1] * 2,
                "rewards": [0, 1, 0, 1] * 2,
                "rows": [8 + 2 * i] * 4 + [9 + 2 * i] * 4,
            }
            for i in range(2)
        ]
        event = {"step": 3, "ranks": ranks}
        self.assertEqual(check_step(event, 16, 2), 4)
        ranks[0]["rows"][0] = 0
        with self.assertRaisesRegex(ValueError, "sample order"):
            check_step(event, 16, 2)

    def test_summary_requires_server_evidence(self):
        from agent.logging import sha
        from training.reasoner_rl.docscope import jsonl

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            trainer = root / "trainer"
            atomic(
                trainer / "checkpoint-2/trainer_state.json",
                {"log_history": [{"step": i, "loss": 0.1} for i in (1, 2)]},
            )
            atomic(root / "gold.json", {str(i): [0] for i in range(8)})
            jsonl(root / "fixed.jsonl", [{"solution": json.dumps({"qid": str(i)})} for i in range(8)])
            run = {
                "steps": 2,
                "start": 0,
                "adapter_before": None,
                "identity": "test",
                "devices": launch.LAYOUTS[6],
                "inputs": {"gold.json": sha(root / "gold.json")},
            }
            atomic(root / "run.json", run)
            events = []
            for step in (1, 2):
                ranks = []
                for rank in (0, 1):
                    rows = [4 * (step - 1) + 2 * rank + j // 4 for j in range(8)]
                    ts = [
                        {
                            "request_id": f"{step}-{rank}-{j}",
                            "replica": j % 4,
                            "qid": str(row),
                            "num_turns": 1,
                            "submitted": [j % 2],
                            "stop": "reasoner_answerable",
                            "probe": [str(step), str(step)],
                            "page_ids": [1],
                            "turns": [{"length": 8}],
                        }
                        for j, row in enumerate(rows)
                    ]
                    ranks.append(
                        {
                            "rank": rank,
                            "backend": "zero2",
                            "sync_count": 1,
                            "gc": True,
                            "engine_steps": step,
                            "skipped_steps": 0,
                            "local_sample_norm": 1.0,
                            "reference_norm": 1.0,
                            "relative_error": 0.0,
                            "sent": str(step),
                            "before": str(step),
                            "after": str(step + 1),
                            "grad_sha": "g",
                            "grad_norm": 1.0,
                            "rows": rows,
                            "advantages": [1, -1] * 4,
                            "rewards": [1, 0] * 4,
                            "trajectories": ts,
                            "peak_alloc_mib": 1,
                        }
                    )
                events.append({"step": step, "wall_s": 1.0, "ranks": ranks})
            with patch.object(checks, "checkpoint"):
                jsonl(trainer / "probe.jsonl", events)
                self.assertEqual(checks.check(root)["status"], "verified")
                for r in events[1]["ranks"]:
                    for t in r["trajectories"]:
                        t["probe"][1] = "1"
                jsonl(trainer / "probe.jsonl", events)
                self.assertEqual(checks.check(root)["status"], "inconclusive")
                events[1]["ranks"][0]["trajectories"][0]["probe"].pop()
                jsonl(trainer / "probe.jsonl", events)
                with self.assertRaisesRegex(ValueError, "replica"):
                    checks.check(root)
            atomic(root / "gold.json", {})
            with self.assertRaisesRegex(ValueError, "changed"):
                checks.check_inputs(root, run)
