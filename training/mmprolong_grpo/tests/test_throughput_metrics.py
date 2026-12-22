"""Use only in-memory Prometheus responses and temporary output files."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from training.mmprolong_grpo.throughput import metrics


def sample(kv, running, waiting, count):
    return metrics._parse(
        f"""# HELP vllm:num_requests_running Scheduler.
vllm:num_requests_running{{model_name="reasoner model",engine="0"}} {running}
vllm:num_requests_waiting{{engine="0"}} {waiting}
vllm:num_requests_waiting_by_reason{{reason="capacity"}} 999
vllm:kv_cache_usage_perc{{engine="0"}} {kv}
vllm:num_preemptions_total{{model_name="qwen",engine="0"}} {count}.0 1730000000000
vllm:num_preemptions_created 12345
vllm:prefix_cache_queries_total {count * 10}
vllm:prefix_cache_hits_total {count * 7}
"""
    )


class MetricsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "sample.jsonl"

    def test_distinct_ports_and_counter_deltas(self):
        samples = [
            sample(0.125, 1, 2, 5),
            sample(0, 0, 0, 19),
            sample(0.875, 48, 0, 7),
            sample(0.5, 64, 1, 19),
        ]
        with (
            patch.object(metrics, "_scrape", side_effect=samples),
            metrics.Monitor([1111, 2222], self.path, interval=60) as monitor,
        ):
            pass
        report = monitor.summary()
        self.assertEqual(report["1111"]["preemptions"], 2)
        self.assertEqual(report["2222"]["preemptions"], 0)
        self.assertEqual(report["1111"]["kv_peak_pct"], 87.5)
        self.assertEqual(report["2222"]["running_peak"], 64)
        self.assertEqual(report["1111"]["waiting_peak"], 2)
        self.assertEqual(report["1111"]["prefix_hit_pct"], 70.0)
        for key in ("running_mean", "waiting_mean", "waiting_zero_pct"):
            self.assertIsNone(report["1111"][key])
        self.assertIsNone(report["2222"]["mm_hit_pct"])
        rows = [json.loads(line) for line in self.path.read_text().splitlines()]
        self.assertEqual(
            [row["phase"] for row in rows], ["start", "start", "end", "end"]
        )
        self.assertGreaterEqual(rows[-1]["elapsed_s"], rows[0]["elapsed_s"])

    def test_occupancy_uses_valid_periodic_readings_per_metric(self):
        def row(running, waiting, phase="sample", error=None):
            return {
                **sample(0.5, 0, 0, 5),
                "running": running,
                "waiting": waiting,
                "phase": phase,
                "error": error,
            }

        report = metrics._summarize(
            [
                row(0, 0, "start"),
                row(60, 0),
                row(81, None),
                row(None, 7),
                row(120, 14, error="invalid"),
                row(0, 0, "end"),
            ]
        )
        self.assertEqual(report["running_mean"], 70.5)
        self.assertEqual(report["waiting_mean"], 3.5)
        self.assertEqual(report["waiting_zero_pct"], 50.0)
        self.assertEqual(report["errors"], 1)

    def test_unavailable_and_reset(self):
        samples = [
            TimeoutError(),
            sample(0, 0, 0, 4),
            sample(0.25, 5, 2, 3),
            sample(0, 0, 0, 0),
        ]
        with (
            patch.object(metrics, "_scrape", side_effect=samples),
            self.assertRaisesRegex(RuntimeError, "generation failed"),
            metrics.Monitor([1111, 2222], self.path, interval=60) as monitor,
        ):
            raise RuntimeError("generation failed")
        report = monitor.summary()
        self.assertEqual(report["1111"]["errors"], 1)
        self.assertEqual(report["1111"]["samples"], 1)
        self.assertIsNone(report["1111"]["preemptions"])
        self.assertIsNone(report["2222"]["preemptions"])

    def test_midrun_peak(self):
        tick = threading.Event()

        def scrape(_port):
            if threading.current_thread() is not threading.main_thread():
                tick.set()
                return sample(0.9375, 96, 4, 7)
            return sample(0, 0, 0, 7)

        with (
            patch.object(metrics, "_scrape", side_effect=scrape),
            metrics.Monitor([1111], self.path, interval=0.01) as monitor,
        ):
            self.assertTrue(tick.wait(timeout=3))
        self.assertEqual(monitor.summary()["1111"]["kv_peak_pct"], 93.75)

    def test_loopback_only_and_missing_metrics(self):
        with patch.object(metrics, "HTTPConnection") as conn:
            proxy = conn.return_value
            response = proxy.getresponse.return_value.__enter__.return_value
            response.status = 302
            with self.assertRaises(metrics.HTTPException):
                metrics._scrape(1122)
            conn.assert_called_once_with("127.0.0.1", 1122, timeout=1.0)
            proxy.request.assert_called_once_with("GET", "/metrics")
            response.status = 200
            response.read.return_value = b"vllm:kv_cache_usage_perc NaN\n"
            with metrics.Monitor([1122], self.path, interval=60) as monitor:
                pass
            report = monitor.summary()["1122"]
            self.assertEqual(report["samples"], 0)
            self.assertIsNone(report["preemptions"])
            self.assertIsNone(report["kv_peak_pct"])

    def test_invalid_or_duplicate_port(self):
        for ports in ([], [0], ["1234"], [2000, 2000], [70000]):
            with self.assertRaises(ValueError):
                metrics.Monitor(ports, self.path)
