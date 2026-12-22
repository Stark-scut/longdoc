"""CPU-only tests of the four-replica driver and its cn7 preflight."""

import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import httpx

from agent.config import defaults
from agent.logging import atomic
from evaluations.agent import run_locator_rl as run


class LocatorRunTest(TestCase):
    def setUp(self):
        temp = self.temp = Path(self.enterContext(TemporaryDirectory()))
        self.output = temp / "run"
        self.argv = ["--output", str(self.output)]
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(
            patch.dict(
                os.environ,
                COLEMBED_URL="http://127.0.0.1:28405",
                LOCATOR_REASONER_URL="http://127.0.0.1:28522/v1",
            )
        )
        baseline = temp / "archive/eval/lora_agent"
        cfg = defaults()
        index = {"index_id": run.INDEX, "index_dir": str(temp)}
        cfg.update(
            model_path=str(run.BASE),
            blocks=str(temp),
            images_dir=str(temp),
            answerable_only=True,
            colembed=index,
        )
        cfg["roles"]["reasoner"].update(
            model="longdoc-lora458",
            checkpoint=str(temp),
            checkpoint_identity={"step": 458},
        )
        atomic(temp / "policy.json", {"lora": {"step": 458}})
        atomic(baseline / "run_config.json", {"config": cfg, "snapshot_files": {}})
        self.enterContext(patch.object(run, "BASELINE", baseline))
        self.enterContext(patch.object(run.evaluation, "verify"))
        self.enterContext(patch.object(run.retrieval, "load_index", return_value=index))
        self.enterContext(patch.object(run, "verify_cohort"))
        self.enterContext(patch.object(run, "select_cases"))
        self.export = self.enterContext(
            patch.object(run, "prepare_locator", return_value={"lora": {"step": 128}})
        )
        self.gpus = self.enterContext(patch.object(run.launcher, "check_gpus"))
        self.enterContext(
            patch.object(run.launcher, "port_available", return_value=True)
        )
        self.spawn = self.enterContext(patch.object(run.subprocess, "Popen"))
        self.cards = {
            "http://127.0.0.1:28405/health": {"index_id": run.INDEX},
            "http://127.0.0.1:28522/v1/models": {
                "data": [
                    {"id": "longdoc-lora458", "root": str(temp), "max_model_len": 65536}
                ]
            },
            run.scoring.pair.JUDGE + "/models": {
                "data": [
                    {
                        "id": run.scoring.ALIAS,
                        "root": str(run.BASE),
                        "max_model_len": 16384,
                    }
                ]
            },
        }
        self.gets = []

        def reply(request):
            self.assertEqual(request.method, "GET")
            self.gets.append(str(request.url))
            return httpx.Response(200, json=self.cards[str(request.url)])

        client = httpx.Client
        self.enterContext(
            patch.object(
                httpx,
                "Client",
                side_effect=lambda **kw: client(
                    transport=httpx.MockTransport(reply), **kw
                ),
            )
        )

    def test_dry_run_four_local_locators(self):
        cases = [{"_sample_index": i, "doc_id": f"doc{i // 7}.pdf"} for i in range(859)]
        with (
            patch.object(run.launcher, "select_cases", return_value=cases),
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(
                run.main(
                    [
                        *self.argv,
                        "--dry-run",
                        "--gpus",
                        "1",
                        "3",
                        "5",
                        "7",
                        "--concurrency",
                        "48",
                    ]
                ),
                0,
            )
        plan = json.loads(out.getvalue()[out.getvalue().index("{") :])
        self.assertEqual(plan["server_gpu_groups"], [[1], [3], [5], [7]])
        self.assertEqual(plan["concurrency_per_replica"], 48)
        self.assertEqual(plan["ports"], [18940, 18941, 18942, 18943])
        self.assertEqual(len(plan["commands"]), 4)
        self.assertEqual(sum(p["questions"] for p in plan["replicas"]), 859)
        for cmd in plan["commands"]:
            self.assertEqual(cmd[cmd.index("--max-num-seqs") + 1], "48")
            self.assertEqual(cmd[cmd.index("--model") + 1], str(run.MERGED))
            self.assertEqual(
                cmd[cmd.index("--served-model-name") + 1 : cmd.index("--host")],
                [run.LOCATOR],
            )
        self.assertFalse(self.output.exists())
        self.assertFalse(self.gets)
        self.gpus.assert_not_called()
        self.spawn.assert_not_called()

    def test_preflight_rejects_docscope_before_launch(self):
        self.assertEqual(run.main([*self.argv, "--check-services"]), 0)
        self.assertCountEqual(self.gets, self.cards)
        self.cards["http://127.0.0.1:28405/health"]["index_id"] = "docscope"
        with self.assertRaisesRegex(ValueError, "MMlongBench-Doc"):
            run.main([*self.argv, "--nohup"])
        self.gpus.assert_not_called()
        self.spawn.assert_not_called()
        self.assertTrue(
            all(call.kwargs["dry_run"] for call in self.export.call_args_list)
        )
        self.assertFalse(self.output.exists())

    def use_local_reasoner(self):
        self.enterContext(patch.object(run, "TRAIN", self.temp / "training"))
        self.enterContext(patch.object(run.data, "MERGED", self.temp))
        self.enterContext(patch.object(run.data, "policy", return_value="verified"))
        atomic(run.TRAIN / "run.json", {"prepared": str(self.temp)})
        atomic(self.temp / "preparation.json", {"policy": "verified"})
        return [*self.argv, "--reasoner-gpu", "4"]

    def test_local_reasoner_is_a_fifth_service_without_a_document_queue(self):
        argv = self.use_local_reasoner()
        cases = [{"_sample_index": i, "doc_id": f"{i // 7}.pdf"} for i in range(859)]
        with (
            patch.object(run.launcher, "select_cases", return_value=cases),
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(run.main([*argv, "--dry-run"]), 0)
        plan = json.loads(out.getvalue()[out.getvalue().index("{") :])
        self.assertEqual(plan["server_gpu_groups"], [[0], [1], [2], [3], [4]])
        self.assertEqual(len(plan["replicas"]), 4)
        self.assertEqual(
            plan["config"]["roles"]["reasoner"]["url"], "http://127.0.0.1:18944/v1"
        )
        self.assertEqual(len(plan["commands"]), 5)
        cmd = plan["commands"][4]
        for flag, value in (
            ("--model", str(self.temp)),
            ("--served-model-name", "longdoc-lora458"),
            ("--port", "18944"),
            ("--max-model-len", "65536"),
            ("--max-num-seqs", "48"),
        ):
            self.assertEqual(cmd[cmd.index(flag) + 1], value)
        self.assertFalse(self.gets)
        self.spawn.assert_not_called()

    def test_local_preflight_never_queries_remote_reasoner(self):
        argv = self.use_local_reasoner()
        del self.cards["http://127.0.0.1:28522/v1/models"]
        self.assertEqual(run.main([*argv, "--check-services"]), 0)
        self.assertCountEqual(self.gets, self.cards)
        self.gets.clear()
        self.assertEqual(run.main([*argv, "--nohup"]), 0)
        self.assertCountEqual(self.gets, self.cards)
        self.gpus.assert_called_once_with([0, 1, 2, 3, 4])
        self.assertIn("--reasoner-gpu", self.spawn.call_args.args[0])

    def test_local_output_is_separate_and_collisions_are_rejected(self):
        old = run.arguments([]).output
        new = run.arguments(["--reasoner-gpu", "4"]).output
        self.assertNotEqual(old, new)
        for argv in (
            ["--reasoner-gpu", "0"],
            ["--port", "65532", "--reasoner-gpu", "4"],
        ):
            with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
                run.arguments(argv)
        argv = self.use_local_reasoner()
        with (
            patch.object(
                run.launcher, "port_available", side_effect=lambda p: p != 18944
            ),
            self.assertRaisesRegex(ValueError, "Reasoner port"),
        ):
            run.main([*argv, "--nohup"])
        self.spawn.assert_not_called()

    def test_wrong_role_or_context(self):
        self.cards[run.scoring.pair.JUDGE + "/models"]["data"][0]["root"] = "tuned"
        self.cards["http://127.0.0.1:28522/v1/models"]["data"][0]["max_model_len"] = (
            8192
        )
        with self.assertRaisesRegex(ValueError, "(?s)reasoner .*extractor "):
            run.main([*self.argv, "--check-services"])
        self.spawn.assert_not_called()

    def test_nohup_child_is_foreground_driver(self):
        argv = [*self.argv, "--gpus", "1", "2", "3", "4", "--concurrency", "48"]
        self.assertEqual(run.main([*argv, "--nohup"]), 0)
        self.gpus.assert_called_once_with([1, 2, 3, 4])
        self.spawn.assert_called_once()
        cmd = self.spawn.call_args.args[0]
        self.assertEqual(cmd[0], "nohup")
        self.assertEqual(
            cmd[cmd.index("-m") + 1 :], ["evaluations.agent.run_locator_rl", *argv]
        )
        self.assertTrue(self.spawn.call_args.kwargs["start_new_session"])
        self.assertTrue((self.output / "launcher.log").exists())

    def test_resume_judge_without_local_servers(self):
        atomic(self.output / "run_config.json", {})
        atomic(self.output / "summary.json", {"run_finished": True})
        with patch.object(run, "finish") as finish:
            self.assertEqual(run.main(self.argv), 0)
        finish.assert_called_once()
        self.assertFalse(self.gets)
        self.gpus.assert_not_called()
        self.spawn.assert_not_called()
        self.export.assert_called_once_with(run.CHECKPOINT, run.MERGED, dry_run=True)

    def test_check_inputs_before_starting_locators(self):
        atomic(
            run.BASELINE / "run_config.json",
            {
                **run.read(run.BASELINE / "run_config.json"),
                "snapshot_files": {"inputs/cases.json": "original"},
            },
        )
        stages = []

        def launch(opts, cfg, *, dedicated_reasoner):
            self.assertIsNone(dedicated_reasoner)
            stages.append(opts.prepare_only)
            if opts.prepare_only:
                atomic(
                    self.output / "run_config.json",
                    {"snapshot_files": {"inputs/cases.json": "changed"}},
                )
            return 0

        with (
            patch.object(run.launcher, "launch", side_effect=launch),
            self.assertRaisesRegex(ValueError, "Selected questions"),
        ):
            run.main(self.argv)
        self.assertEqual(stages, [True])
        self.spawn.assert_not_called()

    def test_agent_then_postprocess(self):
        stages = []
        argv = self.use_local_reasoner()

        def launch(opts, cfg, *, dedicated_reasoner):
            self.assertEqual(dedicated_reasoner, (4, 18944))
            stages.append(opts.prepare_only)
            if opts.prepare_only:
                atomic(self.output / "run_config.json", {"snapshot_files": {}})
            return 0

        with (
            patch.object(run.launcher, "launch", side_effect=launch),
            patch.object(run, "finish") as finish,
            patch.dict(os.environ),
        ):
            self.assertEqual(run.main(argv), 0)
        self.assertEqual(stages, [True, False])
        self.export.assert_called_with(run.CHECKPOINT, run.MERGED, dry_run=False)
        finish.assert_called_once()
        self.assertEqual(
            finish.call_args.args[1]["roles"]["locator"]["checkpoint_identity"],
            {"step": 128},
        )
