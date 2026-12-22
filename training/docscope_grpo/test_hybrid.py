"""CPU-only tests for the paired trainer and judge contract."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from . import hybrid_pair as pair
from . import hybrid_reward as reward
from .hybrid_data import schedule


def answer(value):
    return json.dumps({"analysis": "scratch 92544", "status": "answerable", "answer": value})


class HybridTest(unittest.TestCase):
    def setUp(self):
        self.ref = {
            "qid": "one",
            "question": "How many students?",
            "gold_answer": "41",
            "is_answerable": True,
        }

    def test_format(self):
        for text in (
            "",
            "analysis " + answer("41"),
            answer("41") + answer("5"),
            answer([]),
            answer([2]),
            answer(41),
            answer(""),
            answer("a").replace('"answer":', '"answer":"a","answer":'),
        ):
            self.assertEqual(reward.classify(text, self.ref)[0], -0.1)
        for prefix in ("", "<think>\n\n</think>\n\n"):
            self.assertEqual(reward.classify(prefix + answer("41"), self.ref)[0], 1.0)
        missing = json.dumps({"analysis": "missing", "status": "insufficient", "missing": ["table"]})
        self.assertEqual(reward.classify(missing, self.ref)[0], 0.0)
        other = dict(self.ref, is_answerable=False, gold_answer="")
        self.assertEqual(reward.classify(missing, other)[0], 1.0)
        self.assertEqual(reward.classify(answer("41"), other)[0], 0.0)

    def test_rules(self):
        for gt, pred, expected in [
            ("41", "40", 0),
            ("41", "40.5", 0),
            ("41", "41 or 40", None),
            ("41", "41.0", 1),
            ("1,000", "1000", 1),
            ("55.9%", "55.9", None),
            ("$42,000", "$42000", 1),
            ("1/2", "0.5", 1),
            ("No", "yes", 0),
            ("MW3", '["MW2","MW3"]', None),
            ("$5", "5", None),
        ]:
            self.assertEqual(reward.rule(self.ref["question"], gt, pred)[0], expected)
        task = reward.classify(answer(["foo", "bar"]), self.ref)[2]
        self.assertIn('["foo", "bar"]', task[1])
        self.assertNotIn("92544", task[1])

    def test_retry_dedup_and_cache(self):
        calls = []

        def serve(r):
            body = json.loads(r.content)
            calls.append(body["max_tokens"])
            self.assertNotIn("92544", str(body))
            finish = "length" if len(calls) == 1 else "stop"
            raw = '{"consistent":true,"reason":"same"}'
            return httpx.Response(
                200, json={"choices": [{"finish_reason": finish, "message": {"content": raw}}]}
            )

        with TemporaryDirectory() as folder, httpx.Client(transport=httpx.MockTransport(serve)) as client:
            for _ in range(2):
                result = reward.batch(
                    [answer("forty one")] * 4,
                    [json.dumps(self.ref)] * 4,
                    "http://local",
                    Path(folder),
                    client,
                )
                self.assertEqual([r["score"] for r in result], [1] * 4)
        self.assertEqual(calls, [512, 2048])

    def test_failed_group(self):
        import os

        with (
            TemporaryDirectory() as folder,
            patch.dict(
                os.environ, DOCSCOPE_REPORT=folder, DOCSCOPE_CACHE=folder, DOCSCOPE_JUDGE="http://local"
            ),
            patch.object(reward, "judge", return_value=(None, "judge_failed")),
        ):
            other = dict(self.ref, qid="second")
            result = reward.rewards(
                [answer("forty one")] + [answer("41")] * 7,
                [json.dumps(self.ref)] * 4 + [json.dumps(other)] * 4,
                SimpleNamespace(global_step=0),
            )
            self.assertEqual(result, [0] * 4 + [1] * 4)

    def test_schedule(self):
        def test_pool():
            return [({}, {"qid": str(i), "hits": 3 if i < 112 else 8, "replay": False}) for i in range(264)]

        rows = schedule(test_pool())
        self.assertEqual(rows, schedule(test_pool()))
        self.assertEqual(len(rows), 376)
        for i in range(0, len(rows), 4):
            self.assertEqual(len({v["qid"] for _, v in rows[i : i + 4]}), 4)
            self.assertTrue(any(v["replay"] for _, v in rows[i : i + 4]))

    def test_launch_and_audit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "fixed.jsonl"
            data.write_text("fixture")
            ids = [f"q{i}" for i in range(376)]
            (root / "fixed.audit.jsonl").write_text("".join(json.dumps({"qid": i}) + "\n" for i in ids))

            def fake(cmd, _gpu, _log, **env):
                folder = Path(env["DOCSCOPE_REPORT"])
                n = int(cmd[cmd.index("--max_steps") + 1])
                with (folder / "rewards.jsonl").open("w") as log:
                    for i in range(n):
                        rows = [
                            {"qid": ids[4 * i + j // 4], "route": "mock", "score": j % 2} for j in range(16)
                        ]
                        print(json.dumps({"rows": rows, "seconds": 1, "quarantined": []}), file=log)
                (folder / "logging.jsonl").write_text('{"grad_norm":1.0}\n')
                return SimpleNamespace(poll=lambda: 0, returncode=0)

            with (
                patch.object(pair, "start", fake),
                patch.object(pair.launcher, "check_gpus"),
                patch.object(pair.launcher, "stop_groups"),
                patch.object(pair.train, "verify"),
                patch.object(pair, "gpu_sample", return_value={i: [1, 2] for i in range(7)}),
            ):
                for smoke in (True, False):
                    self.assertTrue(
                        pair.run_pair(
                            root,
                            root / "remote",
                            SimpleNamespace(poll=lambda: None),
                            "",
                            16,
                            smoke,
                            {"rows": 376, "sha256": pair.sha(data)},
                        )
                    )
            report = pair.read(root / "train_b16/summary.json")
            self.assertEqual(report["full"]["mixed_groups"], 376)
            self.assertEqual(report["lora"]["steps"], 94)

    def test_batch_plan(self):
        from accelerate.data_loader import BatchSamplerShard
        from torch.utils.data import BatchSampler
        from trl.trainer.utils import RepeatSampler

        for n in [4, 8, 16]:
            for mode in ("full", "lora"):
                cmd = pair.train_command(mode, Path("dataset"), Path("model"), 1504 // n, n)
                ranks = len(pair.DEVICES[mode])
                accum = int(cmd[cmd.index("--gradient_accumulation_steps") + 1])
                self.assertEqual(ranks * accum, n)
                self.assertEqual(cmd[cmd.index("--dynamic_sample") + 1], "false")
                sampler = RepeatSampler(
                    range(376), mini_repeat_count=4, batch_size=n // 4, repeat_count=accum, shuffle=False
                )
                batches = BatchSampler(sampler, batch_size=accum, drop_last=True)
                streams = [
                    list(BatchSamplerShard(batches, num_processes=ranks, process_index=r))
                    for r in range(ranks)
                ]
                actual = [
                    i for step in range(0, len(streams[0]), accum) for stream in streams for i in stream[step]
                ]
                self.assertEqual(actual, [i for i in range(376) for _ in range(4)])


if __name__ == "__main__":
    unittest.main()
