"""Offline integration tests. Never launch a server or inspect CUDA devices."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import httpx

from agent.logging import atomic, fingerprint, read, sha
from training.locator_grpo.rollout import dataset, launch, progress, verify, worker


class RolloutTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.args = launch.arguments(
            [
                "--foreground",
                "--gpus",
                "3",
                "6",
                "--search-gpu",
                "7",
                "--rollouts",
                "2",
                "--output",
                str(self.out),
            ]
        )
        self.rows = [
            {"index": i, "qid": f"q{i}", "doc_id": "doc", "question": f"Question {i}"} for i in range(3)
        ]
        self.hits = {row["qid"]: [{"page": 0, "score": 1.234567}] for row in self.rows}
        self.calls = []
        self.identity = {
            "rollouts": 2,
            "index_id": "index",
            "questions": fingerprint(self.rows),
            "retrieval": {"batch_size": 8, "cache_gib": 12.0, "wait_ms": 20},
            "total": 6,
        }
        self.manifest = {"index_id": "index", "documents": {"doc": {"pages": [{}]}}}
        self.docs = {"doc": object()}

    def test_full_dataset_and_servers(self):
        # Read only existing CPU metadata. No model import or GPU probe.
        args = launch.arguments(["--dry-run"])
        rows, manifest, index = dataset.load()
        self.assertEqual(len(rows), 1124)
        self.assertEqual(len({r["doc_id"] for r in rows}), 273)
        self.assertTrue(all(set(r) == {"index", "qid", "question", "doc_id"} for r in rows))
        self.assertEqual(len({worker.seed(r["index"], j) for r in rows for j in range(8)}), 8992)
        services = launch.services(args, manifest["index_id"], index)
        self.assertEqual([s.gpu for s in services], [7, *range(7)])
        self.assertEqual(len({s.port for s in services}), 8)
        self.assertIn("training.locator_grpo.rollout.retrieval", services[0].command)
        for s in services[1:]:
            self.assertIn("vllm.entrypoints.openai.api_server", s.command)
            self.assertEqual(s.command[s.command.index("--max-num-seqs") + 1], "48")
            self.assertIn(str(dataset.data.BASE), s.command)
            self.assertNotIn("lora", " ".join(s.command).lower())
            self.assertNotIn("judge", " ".join(s.command).lower())
        with (
            patch(
                "training.locator_grpo.rollout.launch.launcher.check_gpus",
                side_effect=AssertionError,
            ),
            patch("subprocess.Popen", side_effect=AssertionError),
        ):
            out = self.out / "unwritten"
            launch.main(["--dry-run", "--output", str(out)])
            self.assertFalse(out.exists())

    def test_invalid_layout(self):
        for opt in [
            ["--gpus", "1", "1"],
            ["--gpus", "7"],
            ["--concurrency", "0"],
            ["--port", "65534"],
            ["--rollouts", "0"],
        ]:
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                launch.arguments(["--dry-run", *opt])

    def fake_run(self, output, row, rollout_id, document, cfg):
        self.assertIs(document, self.docs["doc"])
        self.assertEqual(cfg["roles"]["locator"]["url"], cfg["roles"]["reasoner"]["url"])
        key = row["index"], rollout_id
        self.calls.append(key)
        fail = key == (0, 0) and self.calls.count(key) == 1
        seed = worker.seed(*key)
        result = {
            "stop_reason": "retrieval_error" if fail else "max_rounds",
            "execution_status": "error" if fail else "incomplete",
            "evidence_memory": {"pages": []},
            "read_pages": [],
            "raw_answer": None,
            "rounds": 15,
        }
        events = [
            dict(event="trajectory_start", **row, rollout_id=rollout_id, seed=seed),
            {
                "event": "tool_result",
                "name": "search",
                "source": "controller_initial_search",
                "outcome": {"ok": not fail, "result": [{"page": 0, "score": 1.23457}]},
            },
            {"event": "session_end", "result": result},
        ]
        trace = output / "traces" / f"{key[0]:04d}-{rollout_id}" / f"{len(self.calls)}.jsonl"
        trace.parent.mkdir(exist_ok=True, parents=True)
        trace.write_text("".join(json.dumps(dict(e, sequence=i + 1)) + "\n" for i, e in enumerate(events)))
        return dict(
            result,
            trace=str(trace.relative_to(output)),
            seed=seed,
            search_seconds=1,
            agent_cost={"elapsed_seconds": 4.2, "by_role": {}},
            over_grpo_budget=False,
            technical_error="retrieval_error" if fail else None,
        )

    def dispatch(self, done):
        with patch.object(worker, "run", self.fake_run):
            progress.dispatch(
                self.args,
                self.rows,
                self.docs,
                "index",
                self.hits,
                done,
                check=lambda: None,
                metrics=lambda: {"queue_depth": 0},
            )

    def test_resume_and_merge(self):
        dataset.prepare(self.out, self.rows, self.identity)
        self.args.retries = 0
        self.dispatch({})
        done = verify.scan(self.out, self.rows, 2)
        self.assertEqual(len(done), 5)
        self.assertNotIn((0, 0), done)
        self.assertEqual(len(self.calls), 6)
        self.assertEqual(read(self.out / "progress.json")["questions_complete"], 2)
        self.dispatch(done)
        self.assertEqual(len(self.calls), 7)
        self.assertEqual(self.calls[-1], (0, 0))
        with patch.object(verify, "verify_initial", return_value=self.cache()):
            result = verify.finish(self.out, self.rows, self.manifest)
            self.assertTrue(result["complete"])
            self.assertEqual(result["merged_sha256"], sha(self.out / "merged.jsonl"))
            verify.check(self.out, self.rows, self.manifest)
            with (self.out / "merged.jsonl").open("a") as out:
                out.write("[]\n")
            with self.assertRaises(ValueError):
                verify.check(self.out, self.rows, self.manifest)
        records = verify.scan(self.out, self.rows, 2)
        (self.out / records[0, 0]["trace"]).write_text("")
        with self.assertRaises(ValueError):
            verify.scan(self.out, self.rows, 2)

    def test_retry_and_wrong_initial(self):
        dataset.prepare(self.out, self.rows, self.identity)
        self.dispatch({})
        self.assertEqual(len(verify.scan(self.out, self.rows, 2)), 6)
        self.assertEqual(len(self.calls), 7)
        self.assertEqual(len(list((self.out / "failures").rglob("*.json"))), 1)
        with self.assertRaises(ValueError):
            dataset.prepare(self.out, self.rows, dict(self.identity, rollouts=3))
        path = self.out / "results/0000-0.json"
        record = read(path)
        with self.assertRaisesRegex(ValueError, "initial observation"):
            verify.validate_trace(self.out, record, self.rows[0], 0, [{"page": 2, "score": 1}])
        record["qid"] = "swapped"
        atomic(path, record)
        with self.assertRaises(ValueError):
            verify.scan(self.out, self.rows, 2)

    def cache(self):
        return {"hits": self.hits, "effective_batch_size": 8, "settings": self.identity["retrieval"]}

    def test_supervisor_nohup_resume_and_cleanup(self):
        argv = ["--output", str(self.out), "--rollouts", "2"]
        processes = [Mock(pid=100 + n, **{"poll.return_value": None}) for n in range(8)]
        with (
            patch.object(dataset, "load", return_value=(self.rows, self.manifest, self.out)),
            patch.object(dataset, "identity", return_value=self.identity),
            patch.object(launch, "check_resources"),
            patch.object(launch.data, "documents", return_value=self.docs),
            patch.object(launch, "verify_initial", return_value=self.cache()),
            patch.object(verify, "verify_initial", return_value=self.cache()),
            patch.object(launch, "wait_ready"),
            patch.object(launch, "health", side_effect=httpx.ReadTimeout("metrics only")),
            patch.object(launch.launcher, "stop_groups") as stop,
            patch.object(worker, "run", self.fake_run),
            patch("subprocess.Popen", side_effect=[Mock(pid=99), *processes]) as spawn,
        ):
            launch.main(["--nohup", *argv])
            cmd = spawn.call_args.args[0]
            self.assertEqual(cmd[0], "nohup")
            self.assertIn("--foreground", cmd)
            self.assertNotIn("--nohup", cmd)
            self.assertTrue(spawn.call_args.kwargs["start_new_session"])
            launch.main(["--foreground", *argv])
            self.assertEqual(
                [a.kwargs["env"]["CUDA_VISIBLE_DEVICES"] for a in spawn.call_args_list[1:]], list("70123456")
            )
            self.assertEqual(stop.call_args.args[0], processes)
            self.assertEqual(read(self.out / "run_status.json")["status"], "finished")
            self.assertEqual(read(self.out / "progress.json")["retrieval"]["unavailable"], "ReadTimeout")
            launch.main(["--foreground", *argv])
            self.assertEqual(spawn.call_count, 9)
            self.assertEqual(len(self.calls), 7)
            launch.main(["--verify", *argv])

    def test_cleanup_on_start_failure(self):
        plan = launch.services(self.args, "index", self.out)
        proc = Mock(pid=1)
        with (
            patch("subprocess.Popen", side_effect=[proc, OSError("mock failure")]),
            patch.object(launch.launcher, "stop_groups") as stop,
            self.assertRaisesRegex(OSError, "mock failure"),
        ):
            launch.generate(self.args, plan, self.rows, self.manifest, {})
        self.assertEqual(stop.call_args.args[0], [proc])

    def test_reject_duplicate_launch(self):
        with (
            launch.locked(self.out),
            self.assertRaisesRegex(RuntimeError, "Already running"),
            launch.locked(self.out),
        ):
            self.fail("a second writer entered the same directory")

    def test_ramp(self):
        self.assertEqual([progress.capacity(48, t) for t in [0, 65, 125]], [12, 24, 48])
        self.assertEqual(progress.capacity(3, 0), 3)
