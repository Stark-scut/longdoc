"""No sockets, devices, or subprocesses. Exercise benchmark and failure handling."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from training.mmprolong_grpo.throughput import bench, servers


def response():
    return {
        "model": "test",
        "usage": {"prompt_tokens": 2048, "completion_tokens": 88},
        "choices": [
            {"index": i, "message": {"content": str(i)}, "finish_reason": "stop"}
            for i in reversed(range(8))
        ],
    }


def measurement():
    return {
        "preemptions": 0,
        "samples": 10,
        "kv_peak_pct": 12,
        "running_peak": 47,
        "waiting_peak": 1,
    }


def workload():
    def make(gpu, idx):
        return {"qid": f"{gpu}-{idx}", "pages": [0], "seed": 8 * (100 * gpu + idx)}

    return {
        "shards": [
            {"warmup": [make(gpu, 0)], "bench": [make(gpu, i) for i in range(1, 17)]}
            for gpu in (6, 7)
        ]
    }


class ThroughputTests(unittest.TestCase):
    def test_parallel_usage_is_already_summed(self):
        r = response()
        r["choices"][0]["finish_reason"] = "length"
        self.assertEqual(
            bench.validate(r, "test"),
            {"prompt_tokens": 2048, "output_tokens": 88, "length_stops": 1},
        )
        for index in (0, 9, True):
            r["choices"][0]["index"] = index
            with self.assertRaises(ValueError):
                bench.validate(r, "test")
        with self.assertRaises(ValueError):
            bench.validate(response(), "wrong")
        for field in ("prompt_tokens", "completion_tokens"):
            r = response()
            r["usage"][field] = 0
            with self.assertRaises(ValueError):
                bench.validate(r, "test")

    def test_recommendation(self):
        stages = [
            {
                "offered_sequences_per_gpu": k,
                "rollouts_min": t,
                "cards": {"6": measurement(), "7": measurement()},
            }
            for k, t in [(48, 84), (64, 98), (96, 100)]
        ]
        self.assertEqual(bench.advise(stages), 64)
        stages[1]["rollouts_min"] = 89
        self.assertEqual(bench.advise(stages), 96)
        stages[2]["cards"]["6"]["preemptions"] = 1
        self.assertEqual(bench.advise(stages), 64)
        stages[1]["cards"]["7"]["preemptions"] = None
        self.assertIsNone(bench.advise(stages))
        self.assertIsNone(bench.advise(stages[:2]))

    def test_middle_and_queue_windows(self):
        records = [
            {"gpu": gpu, "end_s": i * seconds}
            for gpu, seconds in [(6, 1), (7, 2)]
            for i in range(1, 129)
        ]
        self.assertEqual(bench._middle_rate(records, 32), 720)
        self.assertIsNone(bench._middle_rate(records, 96))
        levels = (128, 192, 256)
        stages = [
            {
                "offered_sequences_per_gpu": k,
                "rollouts_min": r,
                "cards": {"6": measurement()},
            }
            for k, r in zip(levels, [91, 97, 100], strict=True)
        ]
        self.assertEqual(bench.advise(stages, levels), 192)
        stages[1]["cards"]["6"]["preemptions"] = 2
        self.assertEqual(bench.advise(stages, levels), 256)

    def test_complete_cpu_rehearsal(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(bench, "Monitor") as mon,
            patch.object(
                bench,
                "request",
                side_effect=lambda item, _: {"seed": item["seed"], "n": 8},
            ),
            patch.object(bench, "_send", side_effect=lambda *_: response()) as send,
            redirect_stdout(io.StringIO()),
        ):
            snapshot = mon.return_value
            snapshot.__enter__.return_value = snapshot
            snapshot.summary.return_value = {str(p): measurement() for p in (1, 2)}
            out = Path(tmp)
            result = bench.benchmark(out, workload(), [6, 7], [1, 2], "test", [])
            self.assertTrue((out / "summary.md").is_file())
            self.assertEqual(
                [s["requests_per_gpu"] for s in result["stages"]], [6, 8, 12]
            )
            self.assertEqual(send.call_count, 2 + 32 * 3)
            for rec in result["stages"]:
                self.assertEqual(rec["rollouts"], 32 * 8)
                self.assertEqual(rec["output_tokens"], 32 * 88)
                self.assertAlmostEqual(rec["rollouts_min"] * rec["wall_s"], 32 * 8 * 60)
                self.assertEqual(set(rec["cards"]), {"6", "7"})
            bodies = [json.loads(c.args[2]) for c in send.call_args_list]
            self.assertEqual(len({r["cache_salt"] for r in bodies}), 4)
            slots = [
                sorted(
                    r["seed"] for r in bodies if r["cache_salt"] == "test-c" + str(n)
                )
                for n in bench.LEVELS
            ]
            self.assertEqual(slots[0], slots[1])
            self.assertEqual(slots[1], slots[2])

    def test_missing_slot_stops_benchmark(self):
        bad = response()
        bad["choices"].pop()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(bench, "Monitor"),
            patch.object(bench, "request", return_value={}),
            patch.object(bench, "_send", return_value=bad),
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(RuntimeError, "incomplete"),
        ):
            bench.benchmark(Path(tmp), workload(), [6, 7], [1, 2], "test", [])

    def test_server_flags(self):
        args = servers.command("profile", 25166)
        for key, value in (
            ("--max-num-seqs", "96"),
            ("--tensor-parallel-size", "1"),
            ("--host", "127.0.0.1"),
            ("--mm-processor-cache-gb", "0"),
            ("--max-model-len", "8192"),
        ):
            self.assertEqual(args[args.index(key) + 1], value)

    def test_busy_checks(self):
        cards = [
            [str(i), "GPU-" + str(i), "RTX A6000", "49000", "48900", "0"]
            for i in (6, 7)
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in (
                "tokenizer.json",
                "config.json",
                "model.safetensors.index.json",
            ):
                (root / name).write_text('{"weight_map":{"a":"config.json"}}')
            with (
                patch.object(servers, "MODEL", root),
                patch.object(servers.socket, "socket") as sock,
                patch.object(servers, "_query") as query,
            ):
                query.side_effect = [cards, [["GPU-6", "123"]]]
                with self.assertRaisesRegex(RuntimeError, "busy"):
                    servers.preflight([6, 7], [25166, 25167])
                sock.assert_not_called()
                query.side_effect = [cards[:1], []]
                with self.assertRaisesRegex(RuntimeError, "distinct"):
                    servers.preflight([6, 7], [25166, 25167])
                query.side_effect = [cards, []]
                self.assertEqual(set(servers.preflight([6, 7], [25166, 25167])), {6, 7})
                query.side_effect = [cards, [["GPU-1", "123"]]]
                self.assertEqual(set(servers.preflight([6, 7], [25166, 25167])), {6, 7})
                query.side_effect = [cards, [["N/A", "123"]]]
                with self.assertRaisesRegex(RuntimeError, "process query"):
                    servers.preflight([6, 7], [25166, 25167])
                query.side_effect = [cards + [cards[1]], []]
                with self.assertRaisesRegex(RuntimeError, "distinct"):
                    servers.preflight([6, 7], [25166, 25167])
                cards[1][-2] = "10000"
                query.side_effect = [cards, []]
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    servers.preflight([6, 7], [25166, 25167])

    def test_only_new_processes_get_cleaned_up(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(
                servers,
                "preflight",
                return_value={6: {"uuid": "GPU-six"}, 7: {"uuid": "GPU-seven"}},
            ),
            patch.object(servers, "_wait"),
            patch.object(servers, "_stop") as stop,
            patch.object(servers.subprocess, "Popen") as spawn,
            redirect_stdout(io.StringIO()),
        ):
            children = [Mock(pid=300), Mock(pid=301)]
            spawn.side_effect = children
            job = Path(temp) / "run"
            job.mkdir()
            with (
                self.assertRaisesRegex(RuntimeError, "injected"),
                servers.replicas(job, [6, 7], [1, 2], "test"),
            ):
                raise RuntimeError("injected")
            stop.assert_called_once_with(children)
            for i, call in enumerate(spawn.call_args_list):
                self.assertEqual(call.kwargs["env"]["CUDA_VISIBLE_DEVICES"], str(6 + i))
                self.assertTrue(call.kwargs["start_new_session"])
