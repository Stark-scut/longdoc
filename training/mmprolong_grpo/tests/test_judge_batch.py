"""Exercise offline dispatch, retry, resume and launch wiring with fakes only."""

import io
import json
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from training.mmprolong_grpo import judge_batch as batch
from training.mmprolong_grpo import judge_dispatch as dispatch
from training.mmprolong_grpo.reward_v3.judge import Judge
from training.mmprolong_grpo.tests.test_judge_workload import draw
from training.mmprolong_grpo.tests.test_scoring import answer, example


class BatchJudgeTests(unittest.TestCase):
    def test_remaining_batch_uses_separate_output_and_worker(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(batch, "REMAINING", Path(tmp)),
            patch.object(batch.servers, "preflight") as check,
            patch.object(batch.subprocess, "Popen", return_value=Mock(pid=17)) as spawn,
            patch.object(
                batch.sys,
                "argv",
                [
                    "judge_batch",
                    "start",
                    "--batch",
                    "remaining",
                    "--gpus",
                    "0,1",
                    "--port-base",
                    "25460",
                ],
            ),
            redirect_stdout(io.StringIO()),
        ):
            batch.main()
            check.assert_called_once_with([0, 1], [25460, 25461])
            self.assertTrue((Path(tmp) / "latest.json").is_file())
            cmd = spawn.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--batch") + 1], "remaining")
            self.assertEqual(batch._sources(Path(tmp)), (batch.remaining_inputs.ROOT,))
            self.assertEqual(
                batch._sources(batch.ROOT),
                (batch.rollout.ROOT, batch.batch_inputs.ROOT),
            )
            self.assertNotEqual(batch.ROOT, batch.REMAINING)

    def test_local_http_contract(self):
        client = Mock()
        response = client.post.return_value
        response.status_code = 200
        choice = {"message": {"content": '{"answer_score":1}'}, "finish_reason": "stop"}
        response.json.return_value = {"model": batch.ALIAS, "choices": [choice]}
        body = {"model": batch.ALIAS}
        self.assertEqual(
            dispatch._post(client, 25266, body), choice["message"]["content"]
        )
        client.post.assert_called_once_with(
            "http://127.0.0.1:25266/v1/chat/completions", json=body
        )
        choice["finish_reason"] = "length"
        with self.assertRaises(ValueError):
            dispatch._post(client, 25266, body)
        response.json.return_value["model"] = "other"
        with self.assertRaises(RuntimeError):
            dispatch._post(client, 25266, body)

    def test_resume_only_misses_and_per_gpu_limit(self):
        ref = example("Which country?", "Norway", "String")
        rows = [(draw(answer("Kingdom of Norway " + str(i))), ref) for i in range(60)]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                dispatch.servers, "replicas", return_value=nullcontext([])
            ) as replicas,
            patch.object(dispatch, "Monitor") as monitor,
            patch.object(dispatch.httpx, "Client") as clients,
            patch.object(dispatch, "_post") as post,
            redirect_stdout(io.StringIO()),
        ):
            monitor.return_value.__enter__.return_value.summary.return_value = {}
            root = Path(tmp)
            config = {"model": batch.ALIAS, "cache": root / "cache", "delays": (0,)}
            judge = Judge(**config)
            tasks = batch.inventory(rows, judge)
            todo = dispatch.uncached(tasks, judge)
            self.assertEqual(len(todo), 60)

            def simulate(folder):
                (root / folder).mkdir()
                return batch.run_replicas(
                    root / folder, config, tasks, todo, [6, 7], [25266, 25267], 128
                )

            bad = tasks[todo[1]][0]

            def respond(client, port, body):
                if json.loads(body["messages"][1]["content"]) == bad:
                    return "malformed"
                return '{"answer_score":0}'

            post.side_effect = respond
            with self.assertRaisesRegex(RuntimeError, "unresolved"):
                simulate("first")
            self.assertEqual(post.call_count, 50)
            self.assertEqual(len(dispatch.uncached(tasks, judge)), 11)
            self.assertTrue(replicas.call_args.kwargs["judge"])
            self.assertEqual(replicas.call_args.kwargs["limit"], 128)
            self.assertEqual(
                [c.kwargs["limits"].max_connections for c in clients.call_args_list],
                [128, 128],
            )
            post.side_effect = None
            post.return_value = '{"answer_score":1}'
            todo = dispatch.uncached(tasks, judge)
            self.assertEqual(simulate("second"), {6: 6, 7: 5})
            self.assertEqual(dispatch.uncached(tasks, judge), [])
            self.assertEqual(post.call_count, 61)
            self.assertEqual(
                json.loads((root / "second/progress.json").read_text())["resolved"], 60
            )

    def test_background_only_local(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(batch.servers, "preflight") as check,
            patch.object(batch.subprocess, "Popen", return_value=Mock(pid=12)) as spawn,
            redirect_stdout(io.StringIO()),
        ):
            batch._start(Path(tmp), [6, 7], [25266, 25267], 128)
            check.assert_called_once_with([6, 7], [25266, 25267])
            cmd = spawn.call_args.args[0]
            for opt, value in (
                ("--gpus", "6,7"),
                ("--port-base", "25266"),
                ("--concurrency-per-gpu", "128"),
            ):
                self.assertEqual(cmd[cmd.index(opt) + 1], value)
            self.assertTrue(spawn.call_args.kwargs["start_new_session"])
            self.assertNotIn("--watch", cmd)
