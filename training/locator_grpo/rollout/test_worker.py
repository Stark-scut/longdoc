"""CPU-only native client, tool and multi-turn contracts, without any services."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from agent.client import Failure
from agent.documents import Document, Page
from agent.logging import Assets
from training.docscope_grpo.prepare import BASE
from training.locator_grpo.rollout import worker


def reply(*, content=None, action=None, prompt=512, generated=40):
    message = {"role": "assistant", "content": content}
    if action:
        name, args = action
        fn = {"name": name, "arguments": json.dumps(args)}
        message["tool_calls"] = [{"id": "call_" + name, "type": "function", "function": fn}]
    choice = {"message": message, "finish_reason": "tool_calls" if action else "stop"}
    usage = {
        "prompt_tokens": prompt,
        "completion_tokens": generated,
        "total_tokens": prompt + generated,
    }
    return httpx.Response(200, json={"choices": [choice], "usage": usage})


class WorkerTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.cfg = worker.config(9000, 9007, "index")
        self.row = {"index": 42, "qid": "qid", "question": "choose?", "doc_id": "doc"}
        pages = {}
        for i in range(2):
            path = self.out / f"{i}.png"
            path.write_bytes(bytes([i]))
            pages[i] = Page(i, path, [{"block_id": i, "content": f"ocr{i}"}], {})
            pages[i].locator_parts()  # warm the image cache before concurrent requests
        self.doc = Document("doc", pages)
        self.rank = patch("agent.tools.rank_pages", return_value=[(1, 2.0), (0, 1.0)])
        self.ranker = self.rank.start()
        self.addCleanup(self.rank.stop)

    def sample(self, replica=0):
        return worker.run(self.out, self.row, replica, self.doc, self.cfg)

    def events(self, result):
        return [json.loads(line) for line in (self.out / result["trace"]).read_text().splitlines()]

    def test_same_model_distinct_seeds(self):
        self.assertEqual(self.cfg["model_path"], str(BASE))
        roles = self.cfg["roles"]
        self.assertEqual(set(roles), {"locator", "reasoner"})
        self.assertEqual({r["url"] for r in roles.values()}, {"http://127.0.0.1:9000/v1"})
        self.assertEqual({r["model"] for r in roles.values()}, {"longdoc-qwen35"})
        self.assertEqual(self.cfg["max_model_len"], 65536)
        self.assertEqual(self.cfg["server"]["mm_processor_cache_gb"], 3)
        seeds = {
            worker.seed(i, replica) + turn for i in range(1124) for replica in range(8) for turn in range(15)
        }
        self.assertEqual(len(seeds), 1124 * 8 * 15)

    def test_parallel_trajectories(self):
        def respond(client, url, *, json, **kwargs):
            self.assertEqual(url, "http://127.0.0.1:9000/v1/chat/completions")
            if json["chat_template_kwargs"]["enable_thinking"]:
                self.assertEqual((json["temperature"], json["top_p"], json["top_k"]), (0.8, 1.0, -1))
                self.assertEqual(json["thinking_token_budget"], 4096)
                page, turn = divmod(json["seed"] - worker.seed(42, 0), 20)
                actions = [
                    ("search", {"query": f"follow-up-{page}"}),
                    ("read_page", {"pages": [page]}),
                    ("store", {"pages": [page]}),
                    ("call_reasoner", {"scope": "all"}),
                ]
                return reply(
                    action=actions[turn],
                    prompt=32000 if page else 500,
                    generated=1025 if page else 20,
                )
            self.assertEqual(json["temperature"], 0)
            self.assertNotIn("tools", json)
            self.assertNotIn("follow-up", str(json["messages"]))
            page = int("ocr1" in str(json["messages"]))
            self.assertNotIn(f"ocr{1 - page}", str(json["messages"]))
            return reply(content=f'{{"status":"answerable","answer":"{page}"}}', prompt=40000)

        with patch.object(httpx.Client, "post", respond), ThreadPoolExecutor(2) as pool:
            results = list(pool.map(self.sample, [0, 1]))
        self.assertEqual(len({r["trace"] for r in results}), 2)
        for i, result in enumerate(results):
            self.assertIsNone(result["technical_error"])
            self.assertEqual(result["raw_answer"], str(i))
            self.assertEqual(result["evidence_pages"], [i])
            self.assertEqual(result["read_pages"], [i])
            self.assertEqual(result["over_grpo_budget"], bool(i))
            self.assertEqual(result["agent_cost"]["http_requests"], 5)
            trace = self.events(result)
            self.assertEqual(trace[0]["event"], "trajectory_start")
            self.assertEqual(trace[0]["rollout_id"], i)
            self.assertEqual(trace[0]["seed"], worker.seed(42, i))
            self.assertEqual(trace[-1]["event"], "session_end")
            self.assertNotIn("base64,", str(trace))
            steps = [e for e in trace if e["event"] == "tool_result"]
            self.assertEqual(steps[0]["source"], "controller_initial_search")
            self.assertEqual(steps[0]["outcome"]["result"][0]["page"], 1)
            self.assertEqual(steps[1]["arguments"]["query"], f"follow-up-{i}")
            self.assertEqual(steps[-2]["outcome"]["result"]["added_pages"], [i])
            self.assertEqual(steps[-1]["outcome"]["result"]["_input_pages"], [i])
            self.assertEqual(result["search_seconds"], steps[0]["seconds"] + steps[1]["seconds"])
            requests = [e for e in trace if e["event"] == "llm_request"]
            self.assertEqual([e["image_count"] for e in requests], [0, 0, 1, 1, 1])
            body = Assets(self.out / "assets").unpack(requests[-1]["body"])
            self.assertIn("data:image/png;base64,", str(body))

    def test_initial_error_cannot_disappear(self):
        self.ranker.side_effect = Failure("retrieval_error", "no search")
        with patch.object(httpx.Client, "post", side_effect=AssertionError("no model request")):
            failed = self.sample()
        self.assertEqual(failed["technical_error"], "retrieval_error")
        self.assertEqual(self.events(failed)[-1]["event"], "session_end")

    def test_retry_seed_and_technical_failure(self):
        with patch.object(httpx.Client, "post", side_effect=httpx.ReadTimeout("slow")) as mocked:
            failed = self.sample()
        self.assertEqual(failed["technical_error"], "timeout")
        seeds = [call.kwargs["json"]["seed"] for call in mocked.call_args_list]
        self.assertEqual(seeds, [worker.seed(42, 0)] * 2)

    def test_image_limit_is_terminal_but_other_bad_requests_are_technical(self):
        for error, reason, technical in (
            ("At most 128 image(s) may be provided in one prompt.", "context_limit", None),
            ("Bad request", "http_400", "http_400"),
        ):
            with patch.object(httpx.Client, "post", return_value=httpx.Response(400, text=error)):
                result = self.sample()
            self.assertEqual(result["stop_reason"], reason)
            self.assertEqual(result["technical_error"], technical)
            self.assertEqual(result["over_grpo_budget"], technical is None)

    def test_timeout_in_controller_fallback_stays_technical(self):
        self.cfg.update(max_rounds=4, late_store_round=False)
        responses = [
            reply(action=("read_page", {"pages": [0]})),
            reply(action=("store", {"pages": [0]})),
            httpx.ReadTimeout("slow"),
            httpx.ReadTimeout("slow"),
        ]
        with patch.object(httpx.Client, "post", side_effect=responses):
            result = self.sample()
        self.assertEqual(result["technical_error"], "timeout")
        self.assertEqual(result["controller_fallback_calls"], 1)
        tools = [e for e in self.events(result) if e["event"] == "tool_result"]
        self.assertEqual(tools[-1]["name"], "call_reasoner")
        self.assertEqual(tools[-1]["source"], "controller_final_reasoner")
        self.assertEqual(tools[-1]["outcome"]["evidence_pages"], [0])

    def test_dynamic_failure_and_successful_restart_keep_both_traces(self):
        self.ranker.side_effect = [
            [(0, 1.0), (1, 0.5)],
            Failure("retrieval_error", "failed on follow-up"),
            [(0, 1.0), (1, 0.5)],
        ]
        self.cfg.update(max_rounds=3, late_store_round=False)
        with patch.object(
            httpx.Client,
            "post",
            side_effect=[
                reply(action=("search", {"query": "follow-up"})),
                reply(action=("read_page", {"pages": [1]})),
            ],
        ):
            failure = self.sample()
            success = self.sample()
        self.assertEqual(failure["technical_error"], "retrieval_error")
        self.assertEqual(failure["seed"], success["seed"])
        self.assertNotEqual(failure["trace"], success["trace"])
        self.assertEqual(self.events(failure)[-1]["result"]["stop_reason"], "retrieval_error")
        self.assertIsNone(success["technical_error"])

    def test_no_resampling_of_protocol_errors_or_round_limit(self):
        actions = [
            ("read_page", {"pages": [1]}),
            ("store", {"pages": [1]}),
            ("call_reasoner", {"scope": "all"}),
        ]
        with patch.object(
            httpx.Client,
            "post",
            side_effect=[*[reply(action=a) for a in actions], reply(content="bad")],
        ):
            result = self.sample()
        self.assertEqual(result["stop_reason"], "reasoner_protocol_error")
        self.assertIsNone(result["technical_error"])
        self.cfg.update(max_rounds=3, late_store_round=False)
        with patch.object(httpx.Client, "post", return_value=reply(action=actions[0])):
            result = self.sample()
        self.assertEqual(result["stop_reason"], "max_rounds")
        self.assertIsNone(result["technical_error"])


if __name__ == "__main__":
    unittest.main()
