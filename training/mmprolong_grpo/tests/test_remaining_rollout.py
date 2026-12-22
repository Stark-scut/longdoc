"""CPU-only simulation of candidate selection, deferred startup and resumption."""

import fcntl
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from training.mmprolong_grpo import gpu_wait, progress, remaining_inputs, rollout
from training.mmprolong_grpo import remaining_rollout as runner
from training.mmprolong_grpo.pilot_store import Store, save
from training.mmprolong_grpo.tests.test_pilot_rollout import fake_reply
from training.mmprolong_grpo.throughput import servers

GPUS = list(range(6))
PORTS = list(range(25360, 25366))
IDS = tuple(f"GPU-{g}" for g in GPUS)
DEVICES = {g: {"uuid": IDS[g]} for g in GPUS}


class RemainingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = self.root / "run_mock"
        self.folder.mkdir()
        self.rows = [
            {
                "qid": str(i),
                "seed": 8 * i,
                "question": "q",
                "ref_sha": "ref",
                "image_sha256": ["x"],
                "pages": [1],
            }
            for i in range(17)
        ]
        config = dict.fromkeys(
            ("prompt_sha", "template_sha", "sampling_sha", "pilot_sha", "run_id"),
            "stable",
        )
        self.store = Store(self.root, self.rows, config)
        self.enterContext(
            patch.object(remaining_inputs, "load", return_value=self.store)
        )
        self.enterContext(patch.object(rollout, "FOLDER", self.root / "inputs"))
        self.spawn = self.enterContext(patch.object(servers.subprocess, "Popen"))
        self.wait = self.enterContext(
            patch.object(gpu_wait, "wait_until_idle", return_value=IDS)
        )
        self.probe = self.enterContext(
            patch.object(servers, "preflight", return_value=DEVICES)
        )

    def metadata(self):
        save(
            self.root / "latest.json",
            {
                "pid": 123,
                "folder": self.folder.name,
                "wait_for_idle": True,
                "gpus": GPUS,
                "total": len(self.rows),
            },
        )
        lock = self.enterContext((self.root / ".lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX)

    def test_eligible_qids_even_from_previous_document(self):
        base = {
            **self.rows[0],
            "document_id": "same",
            "group_id": "same",
            "kind": "single",
            "raw_tokens": 1000,
            "page_hint": False,
            "split": "train",
            "known_example": False,
            "answerable": True,
            "status": "candidate",
            "variant": "T1",
        }
        pool = [{**base, "qid": str(i)} for i in range(17)]
        for change in (
            {"split": "dev"},
            {"known_example": True},
            {"answerable": False},
            {"variant": "U"},
            {"status": "excluded"},
        ):
            pool.append({**base, **change, "qid": "bad"})
        rows = remaining_inputs._ordered(pool, {"0"}, 20261221)
        self.assertEqual(
            rows, remaining_inputs._ordered(reversed(pool), {"0"}, 20261221)
        )
        self.assertEqual({r["qid"] for r in rows}, {str(i) for i in range(1, 17)})
        self.assertEqual(len({r["seed"] for r in rows}), 16)
        self.assertEqual([len(rows[g::6]) for g in GPUS], [3, 3, 3, 3, 2, 2])

    def test_background_does_not_require_idle_cards(self):
        self.spawn.return_value.pid = 321
        runner._launch(self.root, PORTS)
        self.probe.assert_not_called()
        self.wait.assert_not_called()
        self.assertTrue(self.spawn.call_args.kwargs["start_new_session"])
        self.assertEqual(len(self.spawn.call_args.kwargs["pass_fds"]), 1)
        self.assertEqual(
            json.loads((self.root / "latest.json").read_text())["pid"], 321
        )
        self.metadata()
        runner._launch(self.root, PORTS)
        self.spawn.assert_called_once()

    def test_native_u_isolated_background_and_watch(self):
        self.spawn.return_value.pid = 567
        self.assertNotEqual(runner.BATCHES["u"].ROOT, runner.BATCHES["t1"].ROOT)
        with (
            patch.object(runner.unanswerable_inputs, "ROOT", self.root),
            patch.object(
                runner.sys,
                "argv",
                ["remaining_rollout", "start", "--batch", "u", "--watch"],
            ),
            patch.object(progress, "status") as status,
        ):
            runner.main()
            status.assert_called_once_with(self.root, watch=True)
        cmd = self.spawn.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--batch") + 1], "u")
        self.assertNotIn("--watch", cmd)
        info = json.loads((self.root / "latest.json").read_text())
        self.assertEqual(
            (info["batch"], info["total"], info["gpus"]), ("u", 7468, GPUS)
        )
        self.probe.assert_not_called()
        self.wait.assert_not_called()
        self.wait.side_effect = gpu_wait.WaitCancelled()
        with patch.object(
            runner.unanswerable_inputs, "load", return_value=self.store
        ) as loader:
            runner._worker(self.root / info["folder"], PORTS, batch="u")
            loader.assert_called_once()
            remaining_inputs.load.assert_not_called()
        self.wait.assert_called_once_with(GPUS, PORTS, self.root / info["folder"])

    def test_native_u_context_and_selection(self):
        base = {
            **self.rows[0],
            "document_id": "d",
            "group_id": "d",
            "kind": "unanswerable",
            "raw_tokens": 2000,
            "page_hint": False,
            "status": "candidate",
            "split": "train",
            "variant": "U",
            "answerable": False,
            "known_example": False,
            "pages": [0, 2],
        }
        pool = [
            base,
            {**base, "known_example": True},
            {**base, "answerable": True},
            {**base, "variant": "T1", "answerable": True},
            {**base, "split": "dev"},
        ]
        (row,) = remaining_inputs._ordered(pool, set(), 123, variant="U")
        self.assertIs(row["answerable"], False)
        self.assertEqual(row["variant"], "U")
        raw = {
            **base,
            "id": base["qid"],
            "evidence_pages": [],
            "related_context_pages": [2, 0],
            "images": [f"images/d/page{i:03d}.webp" for i in range(3)],
        }
        runner.unanswerable_inputs._check_context(row, raw)
        for change in (
            {"evidence_pages": [1]},
            {"related_context_pages": [0, 1]},
            {"answerable": True},
        ):
            with self.assertRaises(ValueError):
                runner.unanswerable_inputs._check_context(row, {**raw, **change})

    def test_cancellation_and_progress_before_launch(self):
        self.metadata()
        save(self.folder / "pending.json", {"pending": 16})
        save(
            self.folder / "wait.json",
            {"message": "GPU 2 busy", "checked_at": "yesterday"},
        )
        line, _, active = progress.snapshot(self.root)
        self.assertTrue(active)
        self.assertIn("GPU 2 busy", line)
        self.assertIn("1/17", line)
        runner._stop_wait(self.root)
        runner._worker(self.folder, PORTS)
        self.wait.assert_not_called()
        self.spawn.assert_not_called()
        self.assertIn("CANCELLED", progress.snapshot(self.root)[0])

    def test_active_status_without_rescanning_checkpoints(self):
        self.metadata()
        save(
            self.folder / "progress.json",
            {
                "total": 17,
                "completed": 6,
                "new_by_gpu": dict.fromkeys(GPUS, 1),
                "remaining_by_gpu": {g: len(range(g, 17, 6)) - 1 for g in GPUS},
                "seconds": 10,
                "rollouts_min": 288,
            },
        )
        with patch.object(Path, "glob", side_effect=AssertionError("unexpected scan")):
            line, _, active = progress.snapshot(self.root)
        self.assertTrue(active)
        self.assertIn("6/17", line)
        self.assertIn("GPU5 1", line)
        self.assertIn("ETA 00:00:20", line)

    def test_cancel_during_locked_recheck(self):
        self.metadata()

        def cancel(*args):
            runner._stop_wait(self.root)
            return DEVICES

        self.probe.side_effect = cancel
        runner._worker(self.folder, PORTS)
        self.spawn.assert_not_called()
        self.assertTrue((self.folder / "CANCELLED").exists())

    def test_lock_contention_restarts_wait(self):
        with (self.root / ".gpu4.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.wait.side_effect = [IDS, gpu_wait.WaitCancelled()]
            runner._worker(self.folder, PORTS)
        self.assertEqual(self.wait.call_count, 2)
        self.probe.assert_not_called()
        self.spawn.assert_not_called()

    def test_finished_does_not_probe(self):
        self.store.initialize()
        for i in range(len(self.rows)):
            self.store.commit(i, i % 6, "old", fake_reply(i, "old"), 0.1)
        runner._worker(self.folder, PORTS)
        self.wait.assert_not_called()
        self.probe.assert_not_called()
        self.spawn.assert_not_called()
        self.assertTrue(self.store.done.is_file())

    def test_final_recheck_retry_then_six_way_resume(self):
        self.metadata()
        self.store.initialize()
        self.store.commit(3, 3, "old", fake_reply(3, "old"), 0.1)
        self.probe.side_effect = [
            RuntimeError("busy"),
            {**DEVICES, 2: {"uuid": "GPU-changed"}},
            DEVICES,
        ]
        children = [Mock(pid=300 + i) for i in GPUS]
        for child in children:
            child.poll.return_value = None
        self.spawn.side_effect = children

        def respond(client, port, body):
            req = json.loads(body)
            self.assertEqual(port, PORTS[int(req["qid"]) % 6])
            self.assertNotEqual(req["qid"], "3")
            return fake_reply(req["qid"], req["model"])

        with (
            patch.object(servers, "_wait"),
            patch.object(servers, "_stop") as stop,
            patch.object(
                rollout,
                "request",
                side_effect=lambda r, m: {"qid": r["qid"], "model": m},
            ),
            patch.object(rollout, "_send", side_effect=respond) as send,
            patch.object(
                rollout, "ThreadPoolExecutor", wraps=ThreadPoolExecutor
            ) as pools,
            patch.object(rollout, "Monitor") as monitor,
        ):
            monitor.return_value.__enter__.return_value.summary.return_value = {}
            runner._worker(self.folder, PORTS)
        self.assertEqual(self.wait.call_count, 3)
        self.assertEqual(
            [c.kwargs["max_workers"] for c in pools.call_args_list], [16] * 6
        )
        self.assertEqual(send.call_count, 16)
        self.assertEqual(self.spawn.call_count, 6)
        for i, c in enumerate(self.spawn.call_args_list):
            self.assertEqual(c.kwargs["env"]["CUDA_VISIBLE_DEVICES"], str(i))
            args = c.args[0]
            self.assertEqual(args[args.index("--max-num-seqs") + 1], "128")
        stop.assert_called_once_with(children)
        self.assertEqual(self.store.pending(), [])
        self.assertEqual(len(self.store.final.read_text().splitlines()), 17 * 8)
        self.assertEqual(
            json.loads((self.folder / "progress.json").read_text())["resumed"], 1
        )
        runner._stop_wait(self.root)
        self.assertFalse((self.folder / "STOP_WAIT").exists())
