"""Offline checks only. No real GPU query, service or training process."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from . import p3_monitor as monitor, train


class P3Test(unittest.TestCase):
    def test_flags(self):
        full = train.arguments("full", 211, Path("folder"), fixed_data=Path("fixed.jsonl"))
        p3 = train.arguments("p3", 211, Path("folder"), fixed_data=Path("fixed.jsonl"))
        full[full.index("--freeze_vit") + 1] = "true"
        full.insert(full.index("--reward_funcs"), str(train.HERE / "docscope_hybrid_plugin.py"))
        self.assertEqual(p3, full + ["--callbacks", "docscope_p3"])

    def test_probe(self):
        ids = [0, 1, 2, 3]
        idle = [f"{i}, GPU-{i}, 49140, 0" for i in range(8)]
        with patch.object(monitor, "query") as query, \
             patch.object(monitor.psutil, "virtual_memory", return_value=Mock(available=300 * 2**30)) as ram, \
             patch.object(monitor.shutil, "disk_usage", return_value=Mock(free=100 * 2**30)):
            query.side_effect = [idle, ["GPU-4", "GPU-7"], idle, ["GPU-2"],
                                 ["0, GPU-0, 47000, 0", "1, GPU-1, 48000, 5", idle[2]], [], idle, []]
            self.assertFalse(monitor.blocked(ids, "."))
            self.assertIn("GPU 2", monitor.blocked(ids, "."))
            result = monitor.blocked(ids, ".")
            self.assertTrue(all(f"GPU {i}" in result for i in (0, 1, 3)))
            ram.return_value.available = 100 * 2**30
            self.assertIn("RAM", monitor.blocked(ids, "."))

    def test_idle_streak_resets_and_duplicate_prevention(self):
        checks = ["busy", "", subprocess.TimeoutExpired("probe", 12),
                  "", "", "", "reoccupied", "", "", "", ""]
        with TemporaryDirectory() as folder, patch.object(monitor, "blocked", side_effect=checks) as probe, \
             patch.object(monitor.time, "sleep") as sleep, patch.object(monitor, "log"):
            ids = [0, 1, 2, 3]
            handles = monitor.wait_and_lock(ids, Path(folder), Path(folder))
            try:
                self.assertEqual(probe.call_count, len(checks))
                self.assertEqual(sleep.call_count, 8)
                self.assertEqual(len(handles), 5)
                with self.assertRaisesRegex(SystemExit, "already waiting"):
                    monitor.wait_and_lock(ids[::-1], Path(folder), Path(folder))
            finally:
                for f in handles:
                    f.close()
