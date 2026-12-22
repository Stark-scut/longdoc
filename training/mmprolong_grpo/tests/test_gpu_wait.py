"""Exercise the waiting policy entirely with simulated time and devices."""

import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from training.mmprolong_grpo import gpu_wait

GPUS = list(range(6))
PORTS = list(range(25160, 25166))
CARDS = {g: {"uuid": f"GPU-{g}"} for g in GPUS}


class GPUWaitTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())) / "run"
        self.folder.mkdir()
        self.probe = self.enterContext(
            patch.object(gpu_wait.servers, "preflight", return_value=CARDS)
        )
        self.clock = self.enterContext(patch.object(gpu_wait, "time"))
        self.clock.strftime.return_value = "time"
        self.now = 0
        self.clock.monotonic.side_effect = lambda: self.now
        self.clock.sleep.side_effect = self.advance
        self.enterContext(redirect_stdout(io.StringIO()))

    def advance(self, seconds):
        self.now += seconds
        if self.now > 3000:
            self.fail("Unexpectedly long simulated wait")

    def wait(self, **kwargs):
        gpu_wait.wait_until_idle(GPUS, PORTS, self.folder, **kwargs)

    def snapshot(self):
        return json.loads((self.folder / "wait.json").read_text())

    def test_all_cards_must_be_idle_for_full_interval(self):
        self.wait()
        self.assertEqual(self.now, 300)
        self.assertEqual(self.probe.call_count, 6)
        self.probe.assert_called_with(GPUS, PORTS)
        status = self.snapshot()
        self.assertEqual(status["state"], "ready")
        self.assertEqual(status["idle_elapsed_s"], 300)
        self.assertIn("300/300", status["message"])
        self.wait()
        self.assertEqual(self.now, 600)

    def test_busy_errors_incomplete_query_and_gpu_change_reset_timer(self):
        for bad in (
            RuntimeError("busy"),
            OSError("port occupied"),
            subprocess.TimeoutExpired("mock", timeout=1),
            ValueError("N/A"),
            None,
            {g: CARDS[g] for g in GPUS[:5]},
            {**CARDS, 4: CARDS[5]},
            {**CARDS, 4: {}},
            {**CARDS, 0: {"uuid": "GPU-new"}},
        ):
            with self.subTest(bad=bad):
                self.now = 0
                self.probe.side_effect = [CARDS] * 5 + [bad] + [CARDS] * 6
                self.wait()
                self.assertEqual(self.now, 660)

    def test_suspended_worker_cannot_skip_window(self):
        def pause(seconds):
            if self.now == 240:
                self.advance(600)
            else:
                self.advance(seconds)

        self.clock.sleep.side_effect = pause
        self.wait()
        self.assertEqual(self.now, 1140)

    def test_long_probe_invalidates_sample(self):
        def probe(*_):
            if self.now == 300:
                self.advance(100)
            return CARDS

        self.probe.side_effect = probe
        self.wait()
        self.assertEqual(self.now, 760)

    def test_cancel_before_first_and_during_last_check(self):
        marker = self.folder.parent / "STOP_WAIT"
        marker.touch()
        with self.assertRaises(gpu_wait.WaitCancelled):
            self.wait()
        self.probe.assert_not_called()
        self.assertTrue(marker.exists())
        marker.unlink()

        def cancel(*_):
            if self.now == 300:
                (self.folder / "STOP_WAIT").touch()
            return CARDS

        self.probe.side_effect = cancel
        with self.assertRaises(gpu_wait.WaitCancelled):
            self.wait()
        self.assertEqual(self.snapshot()["state"], "cancelled")

    def test_cancel_during_busy_wait(self):
        def cancel(seconds):
            self.advance(seconds)
            (self.folder / "STOP_WAIT").touch()

        self.clock.sleep.side_effect = cancel
        self.probe.side_effect = RuntimeError("busy")
        with self.assertRaises(gpu_wait.WaitCancelled):
            self.wait()
        self.assertEqual(self.now, 5)
        self.assertEqual(self.probe.call_count, 1)

    def test_invalid_configuration_cannot_launch(self):
        for poll, idle in ((0, 1), (60, 0), (10, 1), (float("nan"), 300)):
            with self.assertRaises(ValueError):
                self.wait(poll_s=poll, idle_s=idle)
        for gpus, ports in (([], []), ([0, 0], PORTS[:2]), (GPUS, PORTS[:-1])):
            with self.assertRaises(ValueError):
                gpu_wait.wait_until_idle(gpus, ports, self.folder)
        self.probe.assert_not_called()
