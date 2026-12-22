"""Unit tests for the frozen-answer judge. No GPUs or network."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from evaluations.direct_qa import judge_mmlongbench_v11 as judge


class TestV11(unittest.TestCase):
    def test_reference(self):
        def convert(value):
            return judge.reference(dict(answer_format="List", answer=value))
        self.assertEqual(convert("['A', 'B']"), ('["A", "B"]', 2, 'array'))
        self.assertEqual(convert("0.66"), ("[0.66]", 1, "scalar_as_one_item"))
        self.assertEqual(convert('[]'), ("[]", 0, 'array'))
        self.assertEqual(judge.reference(dict(answer_format="Str", answer="['A']"))[0], "['A']")
        with self.assertRaises(ValueError):
            convert("print('do not execute')")

    def test_only_final_answer(self):
        x = dict(reasoner_outcome="answerable", status="error", pred="old extraction",
                 last_reasoner_result=dict(analysis="B", answer="A"))
        self.assertEqual(judge.candidate(x), "A")
        x["last_reasoner_result"]["answer"] = ["A", "B"]
        self.assertEqual(judge.candidate(x), '["A", "B"]')
        x.update(reasoner_outcome="protocol_fallback", reasoner_protocol_failure={"raw_generation": "raw"})
        self.assertEqual(judge.candidate(x), "raw")
        for route in ("insufficient", "error"):
            self.assertIsNone(judge.candidate(dict(reasoner_outcome=route)))

    def test_outcome_parse(self):
        self.assertEqual(judge.parse_verdict("[Score]: 1 point", None)["score"], 1)
        self.assertEqual(judge.parse_verdict('{"answer_score": 0}', None)["score"], 0)
        for text in ("I do not know", '[Score]: 0 points\n[JSON]: {"answer_score": 1}',
                     '{"answer_score": 2}', '{"answer_score": true}'):
            with self.assertRaises(ValueError):
                judge.parse_verdict(text, None)

    def test_element_f1(self):
        msg = '[JSON]:\n' + chr(96)*3 + 'json\n{"student_answer_count": 2, "covered_count": 2}\n' + chr(96)*3
        self.assertEqual(judge.parse_verdict(msg, 3)["score"], 0.8)
        self.assertEqual(judge.parse_verdict(msg, 2)["score"], 1)
        self.assertEqual(judge.parse_verdict(msg, 1)["score"], 1)
        grouped = '{"student_answer_count":1,"covered_count":2}'
        self.assertEqual(judge.parse_verdict(grouped, 2)["score"], 1)
        self.assertEqual(judge.parse_verdict(grouped, 4)["score"], 0.8)
        self.assertEqual(judge.parse_verdict('{"student_answer_count":9,"covered_count":9}', 8)["score"], 1)
        self.assertEqual(judge.parse_verdict('{"student_answer_count":0,"covered_count":0}', 2)["score"], 0)
        for invalid in ('{"student_answer_count":0,"covered_count":1}',
                        '{"student_answer_count":1,"covered_count":0.5}', 'no answer'):
            with self.assertRaises(ValueError):
                judge.parse_verdict(invalid, 1)

    def test_restore_completed_coverage_only(self):
        with TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            err = Path(tmp) / "errors" / "k.json"
            msg = "Impossible list coverage"
            raw = '{"student_answer_count":2,"covered_count":6}'
            for reason in ("length", "stop"):
                attempt = dict(finish_reason=reason, error=msg, raw=raw)
                judge.atomic(err, dict(request_id="k", attempts=[attempt], error=msg))
                self.assertEqual(judge.recover_coverage_error(cache, "k", 6), reason=="stop")
            self.assertEqual(judge.read(cache/"k.json")["score"], 1)
            self.assertEqual(judge.read(Path(tmp)/"recovered_errors"/"k.json")["attempts"], [attempt])
            self.assertFalse(judge.recover_coverage_error(cache, "k", 6))

    def test_retry(self):
        replies = iter([("length", "[Score]: 0 points"), ("stop", "missing"), ("stop", "[Score]: 1 point")])
        def handler(_):
            reason, raw = next(replies)
            return httpx.Response(200, json={"choices": [{"finish_reason": reason, "message": {"content": raw}}]})
        with httpx.Client(transport=httpx.MockTransport(handler)) as client, patch.object(judge.time, "sleep"):
            result = judge.score_one(client, "http://example.test/v1", {}, None)
            self.assertEqual(result["score"], 1)
            self.assertEqual(len(result["attempts"]), 3)
        with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(400))) as client:
            result = judge.score_one(client, "http://example.test/v1", {}, None)
            self.assertIn("error", result)
            self.assertNotIn("score", result)

    def test_resume_partial(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            args = SimpleNamespace(runs=["Base"], output_dir=path, prompts=Path(__file__),
                                   base_url="http://test/v1", model="test", smoke=True, prepare_only=False,
                                   offline=False)
            cases = [dict(run="Base", id=i, fmt=fmt, gold_count=2 if fmt=="List" else None,
                          old_score=0, route="answerable",
                          request_id=key, source_status="complete")
                     for i, (fmt, key) in enumerate([("Str", "a"), ("Int", "b"), ("Float", "c"), ("List", "d")])]
            requests = {c["request_id"]: ({}, 2 if c["fmt"]=="List" else None) for c in cases}
            def mock_serve(args, requests, cache, done):
                keys = [k for k in requests if k not in done]
                if len(keys) == 4:
                    keys.remove("d")
                else:
                    self.assertEqual(keys, ["d"])
                for k in keys:
                    raw = '[Score]: 1 point' if k!="d" else '{"student_answer_count": 1, "covered_count": 1}'
                    row = dict(request_id=k, attempts=[dict(raw=raw)], **judge.parse_verdict(raw, requests[k][1]))
                    judge.atomic(cache/(k+".json"), row)
                    done[k] = row
            with patch.object(judge, "prompts"), patch.object(judge, "make_cases",
                    return_value=(cases, requests, {})), patch.object(judge, "serve_requests", side_effect=mock_serve):
                with self.assertRaises(SystemExit):
                    judge.run(args)
                out = path / "smoke" / "Base"
                self.assertFalse((out / "summary.csv").exists())
                self.assertTrue((out / "pending.json").exists())
                args.offline = True
                with self.assertRaises(SystemExit):
                    judge.run(args)
                args.offline = False
                judge.run(args)
                with (out/"summary.csv").open(encoding="utf-8-sig") as f:
                    row = next(csv.DictReader(f))
                self.assertEqual(float(row["judge_mean"]), 91.667)
                self.assertFalse((out / "pending.json").exists())


if __name__ == "__main__":
    unittest.main()
