"""Offline protocol, annotation, v1.1 transport and replay checks."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from .hybrid_reward_v2 import score
from .structured_answers import annotate, solution
from .structured_judge import (
    LEGACY_PAIR_ERROR,
    Judge,
    adjudicate,
    batch,
    pair_schema,
    validate,
)


def reply(value):
    return json.dumps(
        {"analysis": "NEVER_SEND_ANALYSIS", "status": "answerable", "answer": value}
    )


REFUSE = '{"analysis":"Missing evidence","status":"insufficient","missing":["total"]}'


class Structured(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = annotate()

    def points(self, index, answer):
        return score(reply(answer), self.refs[index])["score"]

    def test_roundtrip(self):
        self.assertEqual(len(self.refs), 1124)
        self.assertEqual(sum(not r["excluded"] for r in self.refs), 962)
        for r in self.refs:
            answer = r["gold"]
            if r.get("require_roles"):
                answer = [
                    f"{role}: {v}" for role, v in zip(r["roles"], answer, strict=True)
                ]
            self.assertEqual(
                score(REFUSE if answer is None else reply(answer), solution(r))[
                    "score"
                ],
                1,
                r["index"],
            )
        self.assertEqual(self.refs[1]["kind"], "text")
        self.assertEqual(len(self.refs[200]["gold"]), 3)
        self.assertEqual(len(self.refs[1054]["gold"]), 3)
        self.assertEqual(self.refs[429]["gold"], "South Vincom Retail LLC")

    def test_schema_and_status(self):
        self.assertEqual(score(REFUSE, self.refs[34])["score"], 1)
        self.assertEqual(score(REFUSE, self.refs[466])["score"], 0)
        self.assertEqual(self.points(34, "18 hours"), 0)
        for a in [1, [], [12], [""], [None], {}, ["x", []]]:
            self.assertEqual(self.points(34, a), -0.1)
        for raw in [
            "guess",
            "prefix " + REFUSE,
            REFUSE + "suffix",
            '{"analysis":"a","status":"answerable","answer":"1","answer":"2"}',
            '{"status":"answerable","analysis":"a","answer":"1"}',
        ]:
            self.assertEqual(score(raw, self.refs[31])["score"], -0.1)
        self.assertEqual(
            score("<think>\n\n</think>\n\n" + reply(["3"]), self.refs[31])["score"], 1
        )

    def test_scalars(self):
        cases = [
            (459, "9.7", 0),
            (459, "0.7", 1),
            (459, "0.7%", 0),
            (459, "70 bp", 1),
            (885, "33", 1),
            (885, "0.33", 0),
            (885, "33 percentage points", 0),
            (272, "183 million USD", 0),
            (272, "-183 million EUR", 0),
            (272, "-183000000 USD", 1),
            (925, "1,044", 1),
            (925, "1,044 CHF", 0),
            (925, "1,044,000,000 CHF", 1),
            (941, "4337", 0),
            (941, "4,337", 1),
            (941, "4.337", 1),
            (305, "5/24/91", 1),
            (305, "5/24/92", 0),
            (196, ">28 psi", 0),
            (312, "CM00000 – CM11998", 1),
            (312, "CM0-CM11998", 0),
            (996, "14.0", 0),
            (13, "2.021k", 0),
            (803, "no", 0),
            (803, "true", 1),
        ]
        for i, value, expected in cases:
            self.assertEqual(self.points(i, value), expected, (i, value))

    def test_one_to_one(self):
        self.assertEqual(
            self.points(32, "Alternate, Password Protection and On Startup"), 1
        )
        self.assertEqual(self.points(148, "German, Spanish and French"), 1)
        self.assertEqual(self.points(944, "Olivier Bouygues and Martin Bouygues"), 1)
        self.assertEqual(self.points(944, ["Martin Bouygues", "Martin Bouygues"]), 0.5)
        self.assertEqual(
            self.points(944, ["Olivier Bouygues", "Martin Bouygues", "extra"]), 0.8
        )
        self.assertEqual(self.points(944, "Olivier Bouygues"), 2 / 3)
        self.assertEqual(self.points(200, "Shake, Shimmy, shudder and Noise"), 1)
        self.assertEqual(
            self.points(
                1054,
                "System Status, Self-Test and Initialization, Module Configuration",
            ),
            1,
        )
        self.assertEqual(self.points(406, ["7325", "7326", "7327", "9999"]), 0.75)
        self.assertEqual(self.points(967, ["Second", "Third", "First"]), 0)
        self.assertEqual(self.points(968, "Third (11) > First (3) > Second (4)"), 0)
        self.assertEqual(self.points(152, ["6", "5", "3"]), 0)
        self.assertEqual(self.points(152, ["6 verbs", "5 subjects", "3 objects"]), 1)
        self.assertEqual(self.points(164, ["826 mm", "318 mm"]), 0)
        self.assertEqual(self.points(164, ["48-way: 318 mm", "24-way: 826 mm"]), 1)
        self.assertEqual(self.points(164, ["48-way: 826 mm", "24-way: 318 mm"]), 0)

    def test_bad_verdict(self):
        for s in (
            '{"answer_score":true}',
            '{"answer_score":1,"answer_score":0}',
            "yes",
            '[Score]: 0 points\n[JSON]: {"answer_score":1}',
            '{"answer_score":2}',
        ):
            with self.assertRaises(ValueError):
                validate(s, "A", "B")
        for pairs in [[(0, 1)], [(1, 0)], [(0, 0), (0, 0)], [(False, 0)]]:
            raw = json.dumps(
                {"pairs": [{"prediction": i, "reference": j} for i, j in pairs]}
            )
            with self.assertRaises(ValueError):
                validate(raw, ["A"], ["B"])

    def test_step_23_residual_indices_and_retry(self):
        ref = self.refs[542]
        gold = ref["gold"][1:]
        pred = [gold[0].replace("or SEC", "or Original SEC")]
        answer = reply([ref["gold"][0], *pred])
        invalid = '{"pairs":[{"prediction":0,"reference":1}]}'
        sent = []

        def endpoint(request):
            sent.append(json.loads(request.content))
            raw = invalid if len(sent) == 1 else '{"pairs":[]}'
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": raw}}]
                },
            )

        with (
            TemporaryDirectory() as tmp,
            httpx.Client(transport=httpx.MockTransport(endpoint)) as client,
        ):
            judge = Judge(client, tmp, delays=(0, 0))
            legacy, _, _ = judge.requests(ref, gold, pred, legacy=True)
            self.assertEqual(
                legacy,
                "0aa079dfcd9eefd6fed630f63e7d6f9a6e57edbdf450af496369406b86633fee",
            )
            result = score(answer, ref, judge)
            self.assertEqual(result["rule_matched"], 1)
            self.assertEqual(result["score"], 0.5)
            self.assertNotEqual(result["judge_key"], legacy)
            self.assertEqual(len(sent), 2)
            self.assertNotEqual(sent[0]["messages"], sent[1]["messages"])
            for body in sent:
                text = body["messages"][0]["content"]
                self.assertNotIn(invalid, text)
                self.assertNotIn(ref["gold"][0], text)
                schema = body["structured_outputs"]["json"]
                props = schema["properties"]["pairs"]["items"]["properties"]
                self.assertEqual(props["prediction"]["enum"], [0])
                self.assertEqual(props["reference"]["enum"], [0])
            self.assertEqual(score(answer, ref, Judge(None, tmp))["score"], 0.5)

    def test_asymmetric_index_bounds(self):
        for gold, pred in ((1, 2), (3, 1), (12, 5)):
            schema = pair_schema(["a"] * gold, ["b"] * pred)
            props = schema["properties"]["pairs"]["items"]["properties"]
            self.assertEqual(props["prediction"]["enum"], list(range(pred)))
            self.assertEqual(props["reference"]["enum"], list(range(gold)))

    def test_historical_list_cache_is_replay_only(self):
        ref = self.refs[542]
        with TemporaryDirectory() as tmp:
            gold, pred = ["a"], ["b"]
            offline = Judge(None, tmp)
            key, _, _ = offline.requests(ref, gold, pred, legacy=True)
            offline._save(Path(tmp) / (key + ".json"), '{"pairs":[]}', [], 1)
            self.assertEqual(offline(ref, gold, pred)[1]["judge_key"], key)
            # An online run cannot use a response from the retired prompt.
            with self.assertRaises(RuntimeError):
                Judge(object(), tmp, delays=())(ref, gold, pred)

    def test_conflicting_edges(self):
        # Taking the first edge greedily loses a valid second match here.
        links = [
            {"prediction": 0, "reference": 0},
            {"prediction": 1, "reference": 0},
            {"prediction": 0, "reference": 1},
        ]
        for edges in (links, links[::-1], links + links):
            raw = json.dumps({"pairs": edges})
            matched, info = adjudicate(raw, ["A", "B"], ["a", "b"])
            self.assertEqual(matched, links[1:])
            self.assertEqual(info["accepted_pairs"], 2)
        for invalid in (-1, 2, True, 1.0, "0"):
            raw = json.dumps(
                {"pairs": [*links, {"prediction": 0, "reference": invalid}]}
            )
            with self.assertRaises(ValueError):
                adjudicate(raw, ["A", "B"], ["a", "b"])

    def test_docscope_327_live_cache_and_recovery(self):
        ref = self.refs[327]
        answer = reply(
            [
                "Arts",
                "Commerce",
                "Management",
                "Insurance Management",
                "Secretarial Management",
            ]
        )
        raw = (
            '{"pairs":[{"prediction":0,"reference":0},{"prediction":1,"reference":0}]}'
        )
        calls = []

        def endpoint(request):
            calls.append(request)
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": raw}}]
                },
            )

        with (
            TemporaryDirectory() as tmp,
            httpx.Client(transport=httpx.MockTransport(endpoint)) as client,
        ):
            root = Path(tmp)
            result = score(answer, ref, Judge(client, root, delays=(0, 0, 0)))
            self.assertEqual(len(calls), 1)
            self.assertEqual(result["matched"], 4)
            self.assertEqual(result["score"], 8 / 9)
            self.assertEqual(result["accepted_pairs"], 1)
            key = result["judge_key"]
            self.assertEqual(score(answer, ref, Judge(None, root))["score"], 8 / 9)
            old = root / "legacy"
            failure = old / "failures" / f"{key}.json"
            failure.parent.mkdir(parents=True)
            attempts = [{"raw": raw, "error": LEGACY_PAIR_ERROR} for _ in range(3)]
            failure.write_text(json.dumps({"key": key, "failures": attempts}))
            with self.assertRaises(ValueError):
                score(answer, ref, Judge(None, old))
            recovery = Judge(None, old, recover_legacy=True)
            for bad in (
                {"error": "timeout", "raw": None},
                {"error": LEGACY_PAIR_ERROR, "raw": '{"pairs":[]}'},
            ):
                failure.write_text(
                    json.dumps({"key": key, "failures": [*attempts, bad]})
                )
                with self.assertRaises(ValueError):
                    score(answer, ref, recovery)
            failure.write_text(json.dumps({"key": key, "failures": attempts}))
            self.assertEqual(score(answer, ref, recovery)["score"], 8 / 9)
            self.assertTrue(failure.is_file())
            self.assertEqual(score(answer, ref, Judge(None, old))["score"], 8 / 9)

    def test_http_dedup_and_pairs(self):
        sent = []

        def endpoint(request):
            data = json.loads(request.content)
            text = data["messages"][0]["content"]
            self.assertNotIn("NEVER_SEND_ANALYSIS", text)
            sent.append(data)
            if len(sent) == 1:
                return httpx.Response(503)
            if "structured_outputs" in data:
                self.assertNotIn("Napoleon Bonaparte", text)
                raw = '{"pairs":[{"prediction":0,"reference":0}]}'
            else:
                raw = '[Score]: 1 point\n[JSON]: {"answer_score":1}'
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": raw}}]
                },
            )

        with (
            TemporaryDirectory() as tmp,
            httpx.Client(transport=httpx.MockTransport(endpoint)) as client,
        ):
            judge = Judge(client, Path(tmp), delays=(0, 0))
            texts = [reply("Focus Area 2")] * 4
            scores = batch(texts, [self.refs[28]] * 4, judge)
            self.assertEqual([r["score"] for r in scores], [1] * 4)
            self.assertEqual(len(sent), 2)
            self.assertEqual(sum(r["cache_hit"] for r in scores), 3)
            self.assertEqual(
                score(texts[0], self.refs[28], Judge(None, Path(tmp)))["score"], 1
            )
            result = score(
                reply(["Napoleon Bonaparte", "E. Sequin", "E. Sequin"]),
                self.refs[188],
                judge,
            )
            self.assertEqual(result["score"], 0.8)
            self.assertEqual(len(sent), 3)
            self.assertEqual(
                score(reply("33 percentage points"), self.refs[885], judge)["score"], 0
            )
            self.assertEqual(len(sent), 3)
            self.assertEqual(
                score(
                    texts[0], self.refs[28], Judge(client, Path(tmp), version="other")
                )["score"],
                1,
            )
            self.assertEqual(len(sent), 4)

    def test_failed_request(self):
        def fail(req):
            raise httpx.ReadTimeout("unavailable")

        with (
            TemporaryDirectory() as tmp,
            httpx.Client(transport=httpx.MockTransport(fail)) as client,
        ):
            self.assertIsNone(self.points(29, "trauma"))
            with self.assertRaises(RuntimeError):
                score(
                    reply("trauma"),
                    self.refs[29],
                    Judge(client, Path(tmp), delays=(0, 0)),
                )

    def test_binary_structured_retry(self):
        sent = []

        def endpoint(request):
            sent.append(json.loads(request.content))
            raw = "incomplete" if len(sent) == 1 else '{"answer_score":0}'
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": raw}}]
                },
            )

        with (
            TemporaryDirectory() as tmp,
            httpx.Client(transport=httpx.MockTransport(endpoint)) as client,
        ):
            rec = score(
                reply("trauma"), self.refs[29], Judge(client, Path(tmp), delays=(0, 0))
            )
            self.assertEqual(rec["score"], 0)
            self.assertNotIn("structured_outputs", sent[0])
            self.assertIn(
                "answer_score", sent[1]["structured_outputs"]["json"]["properties"]
            )

    def test_quality_preserves_fractional_rewards(self):
        from .lora_metrics import quality

        row = {
            "step": ["1"] * 16,
            "solution": [],
            "DocScopeHybridV2": [],
            "completion": [],
        }
        for k in range(4):
            for answer in (
                "Martin Bouygues",
                "Olivier Bouygues",
                "Martin Bouygues and Olivier Bouygues",
                "Martin Bouygues",
            ):
                row["solution"].append(
                    json.dumps(dict(**solution(self.refs[944]), bench_row=k))
                )
                row["completion"].append(reply(answer))
                row["DocScopeHybridV2"].append(
                    1.0 if " and " in answer else 0.6666666865
                )
        self.assertAlmostEqual(quality(row, 1)["mean_reward"], 0.75)
        self.assertEqual(quality(row, 1)["mixed_group_rate"], 1)
        row["DocScopeHybridV2"][0] = 0.7
        with self.assertRaises(ValueError):
            quality(row, 1)


if __name__ == "__main__":
    unittest.main()
