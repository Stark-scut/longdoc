"""File-only tests against the original pilot's progress format."""

import fcntl
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from training.mmprolong_grpo import progress
from training.mmprolong_grpo.pilot_store import save


class ProgressTests(unittest.TestCase):
    def test_eta_uses_slower_queue_and_only_new_work(self):
        self.assertEqual(progress.estimate({6: 40, 7: 20}, {6: 10, 7: 20}, 30), 120)
        self.assertEqual(progress.estimate({6: 0, 7: 20}, {7: 20}, 30), 30)
        self.assertIsNone(progress.estimate({6: 40, 7: 5}, {7: 5}, 30))
        self.assertEqual(progress.estimate({6: 0, 7: 0}, {7: 2}, 1), 0)
        self.assertEqual(progress.duration(3670), "01:01:10")

    def test_watch_legacy_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "run_old"
            folder.mkdir()
            (root / "questions").mkdir()
            self.assertFalse(progress.snapshot(root)[2])
            save(root / "latest.json", {"folder": folder.name, "pid": 22})
            save(folder / "run.json", {"gpus": [6, 7], "n": 8, "pending": 80})
            with (root / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                self.assertIn("starting", progress.snapshot(root)[0])
                for i in range(42):
                    (root / "questions" / f"{i:04d}.json").touch()
                (root / "questions" / "0050.json.123.tmp").touch()
                save(
                    folder / "progress.json",
                    {
                        "total": 100,
                        "completed": 40,
                        "resumed": 20,
                        "new_by_gpu": {"6": 10, "7": 10},
                        "seconds": 20,
                        "rollouts_min": 480,
                    },
                )
                line, _, active = progress.snapshot(root)
                self.assertTrue(active)
                self.assertIn("42/100", line)
                self.assertIn("ETA 00:00:58", line)
                self.assertIn("GPU6 21", line)
                with (
                    patch.object(progress.time, "sleep", side_effect=KeyboardInterrupt),
                    redirect_stdout(io.StringIO()) as log,
                ):
                    progress.status(root, watch=True)
                self.assertIn("42/100", log.getvalue())
                self.assertTrue(progress.snapshot(root)[2])
            self.assertIn("stopped", progress.snapshot(root)[0])
            (folder / "FAILED").write_text("problem")
            self.assertIn("problem", progress.snapshot(root)[1])
            save(root / "DONE", {"questions": 100, "rollouts": 800})
            line, _, active = progress.snapshot(root)
            self.assertFalse(active)
            self.assertIn("100.0%", line)
            self.assertIn("800 rollouts", line)
