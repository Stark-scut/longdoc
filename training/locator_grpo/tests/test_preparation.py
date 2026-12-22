"""Run the preparation pipeline on real annotations with no live model calls."""

import json
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from agent.logging import read
from training.locator_grpo import data, launch, prepare, selection


class PreparationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / "dataset"
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.dict(os.environ))
        self.args = prepare.arguments(
            ["--output", str(self.root), "--gpus", "2", "3", "--concurrency", "48"]
        )
        self.enterContext(patch.object(prepare.pair, "start", side_effect=AssertionError("live service")))
        self.enterContext(
            patch.object(prepare.launcher, "check_gpus", side_effect=AssertionError("live GPU"))
        )

    def test_one_judge(self):
        cmd = prepare.judge_command(18532, 48)
        for key, value in {
            "--model": str(data.BASE),
            "--served-model-name": prepare.sj.MODEL,
            "--port": "18532",
            "--max-num-seqs": "48",
            "--max-model-len": "16384",
            "--tensor-parallel-size": "1",
        }.items():
            self.assertEqual(cmd[cmd.index(key) + 1], value)

    def test_judge_lifecycle_and_offline_replay(self):
        ref = {
            "qid": "test",
            "gold": "blue",
            "question": "Color?",
            "aliases": [],
            "is_answerable": True,
            "kind": "text",
            "schema": prepare.structured_answers.SCHEMA,
        }
        result = {"status": "answerable", "answer": "azure"}
        calls = []

        def fake_http(req):
            self.assertEqual(req.url.port, 18532)
            calls.append(req.url.path)
            if req.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": prepare.sj.MODEL}]})
            choice = {"finish_reason": "stop", "message": {"content": '{"answer_score":1}'}}
            return httpx.Response(200, json={"choices": [choice]})

        client = httpx.Client(transport=httpx.MockTransport(fake_http))
        with (
            patch.object(prepare.pair, "start") as start,
            patch.object(prepare.launcher, "check_gpus") as check,
            patch.object(prepare.launcher, "wait_ready"),
            patch.object(prepare.launcher, "port_available", return_value=True),
            patch.object(prepare.launcher, "stop_groups") as stop,
            patch.object(prepare.httpx, "Client", return_value=client),
        ):
            verdict = prepare.score(self.root, [ref], [result], self.args)
        self.assertEqual(calls, ["/v1/models", "/v1/chat/completions"])
        check.assert_called_once_with([2])
        self.assertEqual(start.call_args.args[1], [2])
        self.assertEqual(stop.call_args.args[0], [start.return_value])
        self.assertEqual(verdict[0]["score"], 1)
        self.assertEqual(prepare.score(self.root, [ref], [result]), verdict)
        with self.assertRaisesRegex(ValueError, "Missing judge decision"):
            prepare.score(self.root, [ref], [dict(result, answer="orange")])

    def test_interrupted_resume_and_replay(self):
        rows, plan = selection.candidates()
        self.enterContext(patch.object(selection, "candidates", return_value=(rows, plan)))
        self.args.dry_run = True
        prepare.run(self.args)
        self.assertFalse(self.root.exists())
        self.args.dry_run = False
        # Use literal references for this fixture. Exclude residual text needing a live judge.
        outputs = [
            {"qid": r["qid"], "pages": r["pages"], "status": "answerable", "answer": r["raw_answer"]}
            for r in rows
        ]
        verdicts = prepare.reward.score_answers(outputs, [prepare.reference(r) for r in rows])
        for out, verdict in zip(outputs, verdicts, strict=True):
            if verdict["score"] is None:
                out.update(status="insufficient", answer=None)
        seen = []

        def fake_infer(root, pending, manifest, ids, port, concurrency, on_result):
            self.assertEqual((root, ids, concurrency), (self.root, [2, 3], 48))
            self.assertEqual(manifest["index_id"], plan["index_id"])
            seen.append(len(pending))
            if len(seen) == 1:
                on_result(pending[0], outputs[0])
                raise InterruptedError
            for row, out in zip(pending, outputs[1:], strict=True):
                on_result(row, out)

        def fake_top(root, pool, manifest, *args):
            self.assertGreaterEqual(len(pool), 512)
            return {r["qid"]: list(range(10)) for r in pool}

        self.enterContext(patch.object(prepare.gold_infer, "run", side_effect=fake_infer))
        search = self.enterContext(patch.object(prepare.gold_search, "top10", side_effect=fake_top))
        self.enterContext(patch.object(prepare.gold_search, "read_top10", side_effect=fake_top))
        with self.assertRaises(InterruptedError):
            prepare.run(self.args)
        self.assertFalse((self.root / "summary.json").exists())
        prepare.run(self.args)
        prepare.run(self.args)
        self.assertEqual(seen, [892, 891])
        search.assert_called_once()
        self.assertEqual(read(self.root / "summary.json")["selected"]["questions"], 512)
        answers = read(self.root / "answers.json")
        self.assertEqual(len(answers), 512)
        for row in data.lines(self.root / "fixed.jsonl"):
            self.assertEqual(set(row), {"messages", "solution"})
            ids = json.loads(row["solution"])
            self.assertEqual(set(ids), {"bench_row", "qid", "doc_id"})
            self.assertNotIn("t1_full", answers[ids["qid"]])
        selected, manifest = prepare.load(self.root)
        self.assertEqual(len({r["qid"] for r in selected}), 512)
        self.assertEqual(manifest["index_id"], plan["index_id"])
        _, _, run = launch.prepare(
            self.root.parent / "train", 128, None, launch.PORTS, launch.LAYOUTS[6], self.root
        )
        cmd = run["commands"]["train"]
        self.assertEqual(run["reward_mode"], "joint_v1")
        self.assertEqual(cmd[cmd.index("--reward_funcs") + 1], "locator_joint_v1")
        self.assertEqual(cmd[cmd.index("--split_dataset_ratio") + 1], "0")
        self.assertEqual(cmd[cmd.index("--max_steps") + 1], "128")
        (self.root / "answers.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "answers.json"):
            prepare.load(self.root)
