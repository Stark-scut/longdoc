"""Local MMlongBench-Doc retry driver, with all GPU, HTTP and process calls stubbed."""

import io
import subprocess
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch

from agent.logging import read
from evaluations.agent import retry_locator_rl as driver


class RetryLauncherTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.argv = ["--output", str(self.root)]
        self.args = driver.arguments(["--foreground", *self.argv])
        self.ports = self.stub(driver.launcher, "port_available", return_value=True)
        self.gpus = self.stub(driver.launcher, "check_gpus")
        self.spawn = self.stub(driver.subprocess, "Popen")
        self.http = self.stub(driver.httpx, "Client", side_effect=AssertionError("No HTTP"))

    def stub(self, module, name, **kwargs):
        return self.enterContext(patch.object(module, name, **kwargs))

    def test_offline_and_invalid_choices(self):
        for flags in (
            [],
            ["--dry-run", "--gpus", "0", "0", "1", "2", "3"],
            ["--nohup", "--output", str(driver.ORIGINAL)],
        ):
            with self.assertRaises(SystemExit):
                driver.arguments(flags)
        self.stub(driver, "configure", return_value=(Namespace(), {}, {}, {}, {1, 3}))

        def offline(*args, **kwargs):
            print('{"total": 2, "writes": false, "replicas": []}')

        self.stub(driver.launcher, "launch", side_effect=offline)
        driver.main(["--dry-run", *self.argv])
        driver.main(["--dry-run", "--wait-for-idle", *self.argv])
        self.assertFalse(list(self.root.iterdir()))
        for call in (self.gpus, self.ports, self.http, self.spawn):
            call.assert_not_called()

    def test_nohup_and_busy_preflight(self):
        self.stub(driver, "configure", return_value=(None, None, {"questions": []}, {}, set()))
        self.ports.return_value = False
        with self.assertRaisesRegex(ValueError, "occupied"):
            driver.main(["--nohup", *self.argv])
        self.spawn.assert_not_called()
        self.ports.return_value = True
        driver.main(["--nohup", *self.argv])
        self.gpus.assert_called_once_with([1, 2, 3, 4, 5])
        self.assertEqual((self.args.search.gpu, self.args.judge.gpu), (4, 5))
        cmd = self.spawn.call_args.args[0]
        self.assertEqual(cmd[0], "nohup")
        self.assertIn("--foreground", cmd)
        self.assertNotIn("--nohup", cmd)
        self.assertTrue(self.spawn.call_args.kwargs["start_new_session"])
        self.assertEqual(read(self.root / "plan.json"), {"questions": []})

    def test_wait_detaches_even_if_busy(self):
        self.stub(driver, "configure", return_value=(None, None, {}, {}, set()))
        self.ports.return_value = False
        driver.main(["--nohup", "--wait-for-idle", *self.argv])
        self.ports.assert_not_called()
        self.gpus.assert_not_called()
        cmd = self.spawn.call_args.args[0]
        self.assertIn("--foreground", cmd)
        self.assertIn("--wait-for-idle", cmd)

    def simulate_wait(self):
        self.stub(driver, "configure", return_value=(None, None, {}, {}, set()))
        self.clock = self.stub(driver, "time")
        self.now = 0
        self.clock.monotonic.side_effect = lambda: self.now

        def advance(seconds):
            self.now += seconds
            self.assertLess(self.now, 600)

        self.clock.sleep.side_effect = advance
        self.run_retry = self.stub(driver, "run")
        self.wait_argv = ["--foreground", "--wait-for-idle", *self.argv]

    def test_wait_restarts_idle_checks_and_runs_once(self):
        self.simulate_wait()
        self.ports.side_effect = [False] + [True] * 30
        self.gpus.side_effect = [
            None,
            driver.launcher.GPUOccupied("GPU 5 busy"),
            None,
            subprocess.CalledProcessError(1, "nvidia-smi"),
            None,
            None,
        ]
        driver.main(self.wait_argv)
        self.assertEqual(self.now, 180)
        self.assertTrue(all(c.args == ([1, 2, 3, 4, 5],) for c in self.gpus.call_args_list))
        self.run_retry.assert_called_once()
        self.assertEqual(read(self.root / "run_status.json")["status"], "finished")

    def test_wait_can_be_cancelled_during_last_check(self):
        self.simulate_wait()

        def cancel(ids):
            if self.now == 30:
                (self.root / "STOP_WAIT").touch()

        self.gpus.side_effect = cancel
        driver.main(self.wait_argv)
        self.run_retry.assert_not_called()
        self.assertEqual(read(self.root / "run_status.json")["status"], "cancelled")

    def test_gpu_taken_between_wait_and_launch(self):
        self.simulate_wait()
        self.run_retry.side_effect = [driver.launcher.GPUOccupied("GPU 1 taken"), None]
        driver.main(self.wait_argv)
        self.assertEqual(self.now, 60)
        self.assertEqual(self.gpus.call_count, 4)
        self.assertEqual(self.run_retry.call_count, 2)

    def test_lifecycle_cleanup_on_readiness_failure(self):
        self.http.side_effect = None
        search = self.stub(driver.local, "start").return_value
        judge = self.stub(driver.rl.scoring, "serve").return_value
        self.stub(driver.launcher, "wait_ready", side_effect=RuntimeError("failed"))
        stop = self.stub(driver.launcher, "stop_groups")
        with (
            self.assertRaisesRegex(RuntimeError, "failed"),
            driver.services(self.args, {}, {}, {}, judge_only=False),
        ):
            self.fail()
        self.assertEqual(stop.call_args.args[0], [search, judge])

    def setup_run(self, issues):
        self.stub(driver, "check_inputs")
        self.stub(driver.rl, "completed", side_effect=lambda p, cfg: p.is_dir())
        self.stub(driver.retry, "problems", side_effect=issues)
        self.services = self.stub(driver, "services")
        self.wait = self.stub(driver, "wait_for_release")
        self.combine = self.stub(driver.retry, "combine")
        self.finish = self.stub(driver.judge, "finish")
        self.calls = []

        def launch(opts, cfg, *, dedicated_reasoner):
            self.assertEqual(dedicated_reasoner, (3, 19244))
            if not opts.prepare_only:
                self.calls.append((opts.indices, opts.concurrency_per_gpu))
            return 0

        self.stub(driver.launcher, "launch", side_effect=launch)
        return Namespace(prepare_only=False)

    def test_only_failed_ids_retried_and_resume_judge(self):
        opts = self.setup_run([{11: "timeout"}, {}, {11: "timeout"}, {}])
        driver.run(self.args, opts, {}, {}, {}, {3, 11})
        self.assertEqual(self.calls, [("3,11", 12), ("11", 4)])
        self.wait.assert_called_once()
        self.assertEqual(self.combine.call_args.args[1], [self.root / "attempt1", self.root / "attempt2"])
        self.assertEqual(self.finish.call_args.args[2], {3, 11})
        self.calls.clear()
        driver.run(self.args, opts, {}, {}, {}, {3, 11})
        self.assertFalse(self.calls)
        self.assertTrue(self.services.call_args.kwargs["judge_only"])

    def test_unresolved_errors_block_merge(self):
        opts = self.setup_run([{3: "timeout"}, {3: "timeout"}])
        with self.assertRaisesRegex(RuntimeError, "Unresolved"):
            driver.run(self.args, opts, {}, {}, {}, {3})
        self.combine.assert_not_called()
        self.finish.assert_not_called()

    def test_first_search_uses_exact_query_and_index(self):
        manifest = {"index_id": "test", "documents": {"a": {"pages": [{"page_index": 0}]}}}
        rows = [{"qid": "13", "doc_id": "a", "question": "What?"}]
        ranker = MagicMock(manifest=manifest)
        ranker.rank.return_value = [[(0, 0.5)]]
        retrieval = driver.search.retrieval
        settings = {"cache_gib": 12, "batch_size": 1, "wait_ms": 0}
        state = retrieval.prepare_initial(self.root, rows, ranker, settings)
        service = retrieval.QueuedSearch(ranker, rows, state)
        self.addCleanup(service.close)
        req = {"index_id": "test", "doc_id": "a.pdf", "query": "What?", "top_k": 1}
        self.assertEqual(service.search(req)["hits"], [{"page": 0, "score": 0.5}])
        ranker.rank.assert_called_once()
        service.search(dict(req, query="Other?"))
        self.assertEqual(ranker.rank.call_count, 2)
        with self.assertRaises(ValueError):
            service.search(dict(req, index_id="DocScope"))
