"""CPU checks of the full D2 training schedule, monitoring and export validation."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import lora_bench as bench
from . import lora_metrics as metrics


def opts(*extra):
    return bench.options(["--train-zero2", "--gpus", "0", "1", "2", "3", *extra])


class TrainingTest(unittest.TestCase):
    def test_d2_single_rollout(self):
        from swift.arguments import RLHFArguments, RolloutArguments
        from swift.rlhf_trainers.args_mixin import RolloutTrainerArgumentsMixin
        from transformers import HfArgumentParser

        a = bench.options(["--train-zero2", "--hybrid-v2", "--gpus", "0", "1", "2"])
        plan = bench.plan("D2", Path("/tmp"), a)
        self.assertEqual((plan["train"], plan["rollout"]), ([0, 1], [2]))
        self.assertEqual(plan["checkpoints"], [296, 458])
        cmd = plan["commands"]["train"]
        self.assertIn("--nproc-per-node=2", cmd)
        conf, rest = HfArgumentParser(RLHFArguments).parse_known_args(
            cmd[cmd.index("swift.cli.rlhf") + 1 :]
        )
        self.assertEqual(rest, [])
        conf.world_size = 2
        RolloutTrainerArgumentsMixin._init_generation_batch_params(conf)
        self.assertEqual((conf.deepspeed, conf.vllm_mode), ("zero2", "server"))
        self.assertEqual((conf.generation_batch_size, conf.num_generations), (16, 4))
        self.assertEqual(
            (conf.gradient_accumulation_steps, conf.steps_per_generation), (8, 8)
        )
        self.assertEqual(conf.max_steps, 458)
        self.assertEqual(conf.reward_funcs, ["docscope_hybrid_v2"])
        cmd = plan["commands"]["rollout"]
        engine, rest = HfArgumentParser(RolloutArguments).parse_known_args(
            cmd[cmd.index("swift.cli.rollout") + 1 :]
        )
        self.assertEqual(rest, [])
        self.assertEqual(
            (engine.vllm_tensor_parallel_size, engine.vllm_data_parallel_size), (1, 1)
        )
        self.assertEqual(engine.vllm_max_num_seqs, 16)
        self.assertEqual(engine.port, a.port)

    def test_train_plan(self):
        from swift.arguments import RLHFArguments, RolloutArguments
        from swift.rlhf_trainers.args_mixin import RolloutTrainerArgumentsMixin
        from transformers import HfArgumentParser

        a = opts()
        self.assertEqual(a.cases, ["D2"])
        p = bench.plan("D2", Path("/tmp"), a)
        self.assertEqual(p["train"], [0, 1])
        self.assertEqual(p["rollout"], [2, 3])
        self.assertEqual(p["checkpoints"], [74, 148, 222, 296])
        cmd = p["commands"]["train"]
        c, rest = HfArgumentParser(RLHFArguments).parse_known_args(
            cmd[cmd.index("swift.cli.rlhf") + 1 :]
        )
        self.assertEqual(rest, [])
        c.world_size = 2
        RolloutTrainerArgumentsMixin._init_generation_batch_params(c)
        self.assertEqual(c.max_steps, 296)
        self.assertEqual(c.num_generations, 4)
        self.assertEqual(c.generation_batch_size, 16)
        self.assertEqual(c.steps_per_generation, 8)
        self.assertEqual(c.gradient_accumulation_steps, 8)
        self.assertEqual(c.generation_batch_size * c.max_steps, 4736)
        self.assertEqual(
            (c.deepspeed, c.vllm_mode, c.tuner_type), ("zero2", "server", "lora")
        )
        self.assertEqual(c.callbacks, ["docscope_sync_probe"])
        self.assertTrue(c.gradient_checkpointing and c.freeze_vit and c.freeze_aligner)
        self.assertFalse(c.freeze_llm or c.offload_model or c.offload_optimizer)
        self.assertFalse(
            c.async_generate or c.dynamic_sample or c.train_dataloader_shuffle
        )
        self.assertEqual(c.reward_funcs, ["docscope_quantity_v2"])
        self.assertEqual(
            (c.save_strategy, c.save_steps, c.save_total_limit), ("steps", 74, 4)
        )
        self.assertTrue(c.save_only_model)
        cmd = p["commands"]["rollout"]
        engine, rest = HfArgumentParser(RolloutArguments).parse_known_args(
            cmd[cmd.index("swift.cli.rollout") + 1 :]
        )
        self.assertEqual(rest, [])
        self.assertEqual(engine.port, a.port)
        self.assertEqual(
            (engine.vllm_tensor_parallel_size, engine.vllm_data_parallel_size), (1, 2)
        )
        self.assertEqual(engine.vllm_max_num_seqs, 8)
        self.assertEqual(engine.vllm_max_model_len, 10240)

    def test_fallback_ports_and_pinned_pair(self):
        a = opts()
        with patch.object(
            bench.launcher, "port_available", side_effect=[True, False, True, True]
        ):
            bench.select_ports(a)
        self.assertEqual((a.port, a.group_port), (18797, 51247))
        pinned = opts("--port", "18886", "--group-port", "51036")
        with patch.object(bench.launcher, "port_available") as probe:
            bench.select_ports(pinned)
            probe.assert_not_called()
        self.assertEqual((pinned.port, pinned.group_port), (18886, 51036))

    def test_full_schedule(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "source"
            image = root / "page.png"
            image.touch()
            bench.jsonl(
                data / "train.jsonl",
                (
                    {
                        "images": [str(image)],
                        "solution": json.dumps({"gold": str(i)}),
                        "messages": [i],
                    }
                    for i in range(1183)
                ),
            )
            bench.jsonl(
                data / "train.audit.jsonl", ({"qid": i % 598} for i in range(1183))
            )
            checksum = bench.sha(data / "train.jsonl")
            bench.atomic(
                data / "manifest.json",
                {
                    "reward": "docscope_quantity_v2",
                    "retriever": "bm25",
                    "prompt_sha": bench.sha(bench.train.V5C_PROMPT),
                    "max_images": 1,
                    "sha": checksum,
                    "audit_sha": bench.sha(data / "train.audit.jsonl"),
                },
            )
            bench.atomic(
                data / "swift_check.json",
                {"sha": checksum, "total": 1183, "max_tokens": 8175},
            )
            with patch.object(bench, "DATA", data):
                bench.prepare(root, train_zero2=True)
            rows = list(bench.lines(root / "fixed.jsonl"))
            audit = list(bench.lines(root / "fixed.audit.jsonl"))
            self.assertEqual([r["messages"][0] for r in rows], [*range(1183), 0])
            self.assertEqual(
                [json.loads(r["solution"])["bench_row"] for r in rows],
                list(range(1184)),
            )
            self.assertEqual(sum(r["padding"] for r in audit), 1)
            self.assertTrue(audit[-1]["padding"])
            self.assertEqual(audit[-1]["source_line"], 1)
            self.assertEqual(bench.sha(data / "train.jsonl"), checksum)

    def test_monitor_replay(self):
        right = '{"analysis":"ok","status":"answerable","answer":"2"}'
        missing = '{"analysis":"unknown","status":"insufficient","missing":["page"]}'
        self.assertIsNone(metrics.single_object(right + right))
        text = ["<think>\n\n</think>\n\n" + right, "intro " + right, missing, "2"] * 4
        row = {
            "step": ["1"] * 16,
            "completion": text,
            "solution": [
                json.dumps({"question": "n?", "gold": "2", "bench_row": i // 4})
                for i in range(16)
            ],
            "DocScopeQuantity": [1, -0.1, 0, -0.1] * 4,
        }
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "trainer/completions.jsonl"
            file.parent.mkdir()
            line = json.dumps(row) + "\n"
            file.write_text(line[:-10])
            tracker = metrics.CompletionTracker(root)
            tracker.poll()
            self.assertFalse(tracker.rows)
            file.write_text(line + line)
            tracker.poll()
            tracker.poll()
            self.assertEqual(len(tracker.rows), 1)
            summary = tracker.finish(
                [{"step": 1, "ranks": [{"rewards": row["DocScopeQuantity"]}]}],
                [
                    {
                        "reward": 0.2,
                        "completions/mean_length": 12,
                        "completions/clipped_ratio": 0.0,
                    }
                ],
                [1],
            )
            overall = summary["overall"]
            self.assertEqual(overall["completions"], 16)
            self.assertEqual(overall["strict_accuracy"], 0.25)
            self.assertEqual(overall["relaxed_accuracy"], 0.5)
            self.assertEqual(overall["format_valid_rate"], 0.5)
            self.assertEqual(overall["insufficient_rate"], 0.25)
            self.assertEqual(overall["mixed_group_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
