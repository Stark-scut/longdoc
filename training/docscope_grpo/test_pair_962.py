"""Offline tests of the 458-step gate, independent scheduling and evaluation recovery."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from agent.logging import atomic, read, sha

from . import pair_962 as pair


class PairTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_seven_gpu_allocation(self):
        self.assertEqual(pair.GPUS, {"lora": [0, 1, 2], "full": [3, 4, 5, 6]})
        self.assertEqual(
            pair.EVAL_GPUS,
            {
                "lora_gold": [0],
                "lora_agent": [1, 2],
                "full_gold": [3, 4],
                "full_agent": [5, 6],
            },
        )
        for mode, ids in pair.GPUS.items():
            cmd = pair.command(self.root, mode)
            self.assertEqual(
                cmd[cmd.index("--gpus") + 1 : cmd.index("--output-dir")],
                list(map(str, ids)),
            )
        with (
            patch.object(pair.sys, "argv", ["pair_962", "--preflight"]),
            patch.object(pair.subprocess, "run", return_value=Mock(returncode=0)),
            patch.object(pair.launcher, "check_gpus") as check,
        ):
            self.assertEqual(pair.main(), 0)
            check.assert_called_once_with(list(range(7)))

    def test_only_final_verified_lora(self):
        folder = pair.train_dir(self.root, "lora")
        ckpt = folder / "D2/trainer/checkpoint-458"
        early = ckpt.with_name("checkpoint-296")
        for step, path in zip((296, 458), (early, ckpt), strict=True):
            atomic(path / "trainer_state.json", {"global_step": step})
        file = ckpt / "adapter_model.safetensors"
        file.write_bytes(b"example")
        last = {"step": 458, "checkpoint": str(ckpt), "sha256": sha(file)}
        info = {
            "D2": {
                "status": "ok",
                "steps": 458,
                "adapters": [last],
                "quality": {"overall": {}},
            }
        }
        with patch.object(pair, "check_plan", return_value={}):
            atomic(folder / "summary.json", info)
            self.assertEqual(pair.verified(self.root, "lora")[0], ckpt)
            last["checkpoint"] = str(early)
            atomic(folder / "summary.json", info)
            with self.assertRaises(ValueError):
                pair.verified(self.root, "lora")
            last["checkpoint"] = str(ckpt)
            file.write_bytes(b"different")
            atomic(folder / "summary.json", info)
            with self.assertRaises(ValueError):
                pair.verified(self.root, "lora")

    def test_full_refuses_intermediate_and_stale_weights(self):
        folder = pair.train_dir(self.root, "full")
        for step in (296, 458):
            ckpt = folder / "trainer" / f"checkpoint-{step}"
            atomic(ckpt / "trainer_state.json", {"global_step": step})
        info = {
            "status": "ok",
            "steps": 458,
            "checkpoint": str(ckpt),
            "quality": {"overall": {}},
            "changed_sync_pairs": 1,
        }
        with patch.object(pair, "check_plan", return_value={"checkpoint": str(ckpt)}):
            atomic(folder / "summary.json", info)
            self.assertEqual(pair.verified(self.root, "full")[0], ckpt)
            for update in (
                {"steps": 296},
                {"changed_sync_pairs": 0},
                {"status": "failed"},
            ):
                atomic(folder / "summary.json", {**info, **update})
                with self.assertRaises(ValueError):
                    pair.verified(self.root, "full")

    def simulate(self, *, resume=False, fail=False):
        events = []
        started = set()

        def launch(root, name):
            events.append("+" + name)
            started.add(name)
            p = Mock(pid=1234)
            p.poll.side_effect = (
                [None, None, 0] if name == "full" else [int(name == "lora" and fail)]
            )
            return p

        def collect(root, name, results):
            if (
                resume
                and name in ("full_agent", "judge_full_agent")
                and name not in started
            ):
                raise FileNotFoundError
            events.append("-" + name)
            results[name] = {"acc_pct": 1, "f1_pct": 1, "total": 1}

        with (
            patch.object(pair, "start", side_effect=launch),
            patch.object(pair, "collect", side_effect=collect),
            patch.object(pair.time, "sleep"),
            redirect_stdout(StringIO()),
        ):
            rc = pair.supervise(self.root, resume)
        self.assertEqual(rc, int(fail))
        self.assertTrue((self.root / "summary.md").is_file())
        return events

    def test_eval_runs_as_ready_and_judge_waits(self):
        events = self.simulate()
        self.assertLess(events.index("-lora"), events.index("+lora_agent"))
        self.assertLess(events.index("+lora_gold"), events.index("-full"))
        self.assertLess(events.index("-full"), events.index("+judge_lora_gold"))
        jobs = [s for s in events if s[1:].startswith("judge_")]
        self.assertEqual([s[0] for s in jobs], ["+", "-"] * 4)
        self.assertEqual(
            set(read(self.root / "summary.json")["state"].values()), {"ok"}
        )

    def test_failure_isolation(self):
        events = self.simulate(fail=True)
        self.assertNotIn("+lora_gold", events)
        self.assertNotIn("+judge_lora_agent", events)
        self.assertIn("-judge_full_agent", events)
        self.assertEqual(events.count("+lora"), 1)

    def test_recover_only_missing_stages(self):
        events = self.simulate(resume=True)
        self.assertEqual(
            [s for s in events if s.startswith("+")],
            ["+full_agent", "+judge_full_agent"],
        )
