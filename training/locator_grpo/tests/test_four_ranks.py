"""CPU checks of four-rank ZeRO-2 diagnostics and full checkpoint recovery."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.logging import atomic
from training.locator_grpo import checks
from training.reasoner_rl.docscope import jsonl


class FourRankTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.run = {
            "start": 8,
            "steps": 9,
            "identity": "fixture",
            "inputs": {},
            "devices": {"train": [0, 1, 2, 3], "rollout": [4, 5]},
            "adapter_before": "before",
        }
        atomic(self.root / "run.json", self.run)

    def test_resume_and_replay(self):
        trainer = self.root / "trainer"
        ckpt = trainer / "checkpoint-9"
        tag = ckpt / "global_step9"
        tag.mkdir(parents=True)
        atomic(ckpt / "trainer_state.json", {"global_step": 9, "log_history": [{"step": 9, "loss": 0.25}]})
        (ckpt / "latest").write_text(tag.name)
        for file in (
            ckpt / "adapter_model.safetensors",
            ckpt / "adapter_config.json",
            tag / "mp_rank_00_model_states.pt",
        ):
            file.write_text("mock")
        jsonl(self.root / "fixed.jsonl", ({"solution": json.dumps({"qid": str(i)})} for i in range(36)))
        atomic(self.root / "gold.json", {str(i): [1] for i in range(36)})
        ranks = []
        for rank in range(4):
            (ckpt / f"rng_state_{rank}.pth").write_text("mock")
            (tag / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt").write_text("mock")
            row = 32 + rank
            rewards = [0, 1, 0, 1] if rank == 3 else [0] * 4
            ranks.append(
                {
                    "rank": rank,
                    "before": "before",
                    "after": "after",
                    "grad_sha": "grad",
                    "sync_count": 1,
                    "grad_norm": 1,
                    "backend": "zero2",
                    "engine_steps": 9,
                    "skipped_steps": 0,
                    "reference_norm": 1,
                    "local_sample_norm": 4 if rank == 3 else 0,
                    "relative_error": 0,
                    "sent": "merged",
                    "gc": True,
                    "peak_alloc_mib": 1,
                    "rows": [row] * 4,
                    "rewards": rewards,
                    "advantages": [-1, 1, -1, 1] if rank == 3 else [0] * 4,
                    "trajectories": [
                        {
                            "request_id": f"{rank}-{replica}",
                            "qid": str(row),
                            "replica": replica,
                            "probe": ["v0", "v1"],
                            "stop": "done",
                            "num_turns": 1,
                            "turns": [{"length": 2}],
                            "submitted": [score],
                            "page_ids": [score],
                        }
                        for replica, score in enumerate(rewards)
                    ],
                }
            )
        event = {"step": 9, "ranks": ranks, "wall_s": 5}
        jsonl(trainer / "probe.jsonl", [event])
        self.assertEqual(checks.checkpoint(ckpt, "fixture", expected_world=4), (9, "after"))
        summary = checks.check(self.root)
        self.assertEqual((summary["trajectories"], summary["mixed_groups"]), (16, 1))
        with self.assertRaisesRegex(ValueError, "4-rank"):
            checks.checkpoint(ckpt, "fixture", expected_world=2)
        for file in [ckpt / "rng_state_3.pth", tag / "bf16_zero_pp_rank_3_mp_rank_00_optim_states.pt"]:
            moved = file.with_name("wrong_" + file.name.replace("3", "4"))
            file.rename(moved)
            with self.assertRaisesRegex(ValueError, "ZeRO"):
                checks.checkpoint(ckpt, "fixture")
            moved.rename(file)
        ranks[3]["rows"][0] = 34
        jsonl(trainer / "probe.jsonl", [event])
        with self.assertRaisesRegex(ValueError, "sample order"):
            checks.checkpoint(ckpt, "fixture")

    def test_policy_statistics_use_replayed_submission_and_known_initial_search(self):
        refs = {"q": [1, 2]}
        samples = [
            {"qid": "q", "searches": [[1], [2]], "read": [1, 1, 2, 3], "stored": [1, 2, 3]},
            {"qid": "q", "searches": [[1]], "read": [1, 2], "stored": [1, 2], "stop": "context_limit"},
            {"qid": "q", "searches": [[1, 2]], "read": [1], "stored": [1]},
            {"qid": "q"},
        ]
        details = [
            {"source": "model", "pages": [1, 2, 3]},
            {"source": None, "pages": []},
            {"source": "controller_correction", "pages": [1]},
            {"source": None, "pages": []},
        ]
        stats = checks.submission_metrics(samples, details, refs)
        self.assertEqual(stats["policy_submission_rate"], 0.5)
        self.assertEqual(stats["policy_full_submission_rate"], 0.25)
        self.assertEqual(stats["initial_search_incomplete"], 2)
        self.assertEqual(stats["policy_recovered_after_initial_miss"], 1)
        self.assertEqual(stats["policy_recovery_rate"], 0.5)
        self.assertEqual(stats["context_limit_rate"], 0.25)
        self.assertEqual(stats["mean_read_pages"], 2)
        self.assertEqual(stats["mean_stored_pages"], 2)
        unknown = checks.submission_metrics(samples[-1:], details[-1:], refs)
        self.assertIsNone(unknown["mean_read_pages"])
        self.assertIsNone(unknown["policy_recovery_rate"])

    def test_gradient_from_one_rank_is_averaged_across_four(self):
        import torch
        from deepspeed import DeepSpeedEngine

        from training.docscope_grpo import docscope_lora_probe as base
        from training.locator_grpo.locator_train import LocatorProbe

        self.assertEqual(base.SyncProbe.supported_world_sizes, (2,))
        p = torch.nn.Parameter(torch.ones(2))
        model = MagicMock(spec=DeepSpeedEngine)
        model.module = SimpleNamespace(is_gradient_checkpointing=True)
        model.optimizer = SimpleNamespace(cpu_offload=False)
        model.zero_optimization_stage.return_value = 2
        model.dp_world_size = 4
        model.train_batch_size.return_value = 16
        model.gradient_accumulation_steps.return_value = 4
        model.is_gradient_accumulation_boundary.return_value = True
        model.get_global_grad_norm.return_value = 5.0
        model.global_steps, model.skipped_steps = 1, 0
        args = SimpleNamespace(deepspeed=True, gradient_accumulation_steps=4)
        probe = LocatorProbe(args, MagicMock())
        probe.root = self.root / "trainer"
        probe.batch = 16
        probe.params = [("module.language_model.lora_B.weight", p)]
        probe.world = 2
        with self.assertRaisesRegex(ValueError, "4 Locator ranks"):
            probe.setup_backend(model, args)
        probe.world, probe.rank, probe.previous = 4, 0, "before"
        with (
            patch.object(base.dist, "all_reduce", side_effect=lambda x: x.add_(torch.tensor([12.0, 16.0]))),
            patch("deepspeed.utils.safe_get_full_grad", return_value=torch.tensor([3.0, 4.0])),
        ):
            probe.setup_backend(model, args)
            probe.on_step_begin(args, None, None)
            (p.sum() * 0).backward()
            model.step()
            probe.on_train_end(args, None, None)
        self.assertEqual(probe.local["local_sample_norm"], 0)
        self.assertEqual(probe.local["reference_norm"], 5)
        self.assertEqual(probe.local["relative_error"], 0)
