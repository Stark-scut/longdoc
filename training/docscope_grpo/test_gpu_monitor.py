"""Offline launcher tests. No GPU or training process is used."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import gpu_monitor as monitor


class Child:
    def __init__(self, ticks, code):
        self.ticks, self.code = ticks, code
        self.returncode = None

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.ticks -= 1
        if timeout is not None and self.ticks > 0:
            raise subprocess.TimeoutExpired("trainer", timeout)
        self.returncode = self.code
        return self.code


class MonitorTest(unittest.TestCase):
    def test_recovery_and_failed_training(self):
        readings = ["7, 42000, 80\n4, 43000, 20\n", subprocess.TimeoutExpired("probe", 10),
                    "4, 44000, 60\n7, 40000, 40\n"]
        with TemporaryDirectory() as tmp, patch.object(
                subprocess, "check_output", side_effect=readings) as query:
            folder = Path(tmp)
            self.assertEqual(monitor.wait_with_monitor(Child(3, 9), folder, [4, 7]), 9)
            self.assertIn("--id=4,7", query.call_args.args[0])
            records = list(map(json.loads, (folder / "resources.jsonl").read_text().splitlines()))
            self.assertEqual(records[0]["gpu"]["7"], [42000, 80])
            self.assertIn("sampling_error", records[1])
            summary = json.loads((folder / "resources_summary.json").read_text())
            self.assertEqual(summary["exit_code"], 9)
            self.assertEqual(summary["samples"], 2)
            self.assertEqual(summary["sampling_errors"], 1)
            self.assertEqual(summary["avg_gpu_util_pct"], 50)
            self.assertEqual(summary["per_gpu"]["4"], {"avg_gpu_util_pct": 40, "sampled_peak_mib": 44000})

    def test_missing_reading_is_not_zero(self):
        with TemporaryDirectory() as tmp, patch.object(subprocess, "check_output", return_value=""):
            folder = Path(tmp)
            self.assertEqual(monitor.wait_with_monitor(Child(1, 0), folder, [5]), 0)
            summary = json.loads((folder / "resources_summary.json").read_text())
            self.assertIsNone(summary["avg_gpu_util_pct"])
            self.assertIsNone(summary["per_gpu"]["5"]["sampled_peak_mib"])

    def test_existing_file_preserved(self):
        with TemporaryDirectory() as tmp, patch.object(subprocess, "check_output") as query:
            path = Path(tmp) / "resources.jsonl"
            path.write_text("existing")
            self.assertEqual(monitor.wait_with_monitor(Child(1, 2), path.parent, [4]), 2)
            self.assertEqual(path.read_text(), "existing")
            query.assert_not_called()
