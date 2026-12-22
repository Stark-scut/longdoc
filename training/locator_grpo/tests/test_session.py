"""No models, servers or network. Exercise the actual Agent and its tool checks."""

import asyncio
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from PIL import Image

from agent.client import Failure
from agent.documents import Document, Page
from training.locator_grpo.session import Session, action, config, f2


def call(name, **fields):
    params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in fields.items())
    return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


def sample(text):
    return "inspect\n</think>\n\n" + text + "<|im_end|>"


def answer(request):
    body = json.loads(request.content)
    assert body["model"] == "longdoc-lora458"
    assert body["chat_template_kwargs"]["enable_thinking"] is False
    assert "block_id" in str(body["messages"])
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {
                        "content": json.dumps({"analysis": "ok", "status": "answerable", "answer": "blue"})
                    },
                    "finish_reason": "stop",
                }
            ]
        },
    )


class SessionTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # Offline sandboxes may suppress asyncio socketpair wakeups from worker threads.
        loop = asyncio.get_running_loop()

        def tick():
            self.timer = loop.call_later(0.01, tick)

        tick()
        self.addCleanup(lambda: self.timer.cancel())

    def setUp(self):
        self.pool = self.enterContext(ThreadPoolExecutor(max_workers=4))
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        pages = {}
        for i in range(3):
            file = Path(directory.name) / f"page_{i}.png"
            Image.new("RGB", (64 + i * 32, 96), "blue").save(file)
            pages[i] = Page(i, file, [{"block_id": 1, "content": "page"}], {})
        self.doc = Document("doc", pages)
        self.conf = config(18521, 18522, "test-index")
        rank = patch("agent.tools.rank_pages", return_value=[(2, 0.7), (0, 0.6)])
        self.rank = rank.start()
        self.addCleanup(rank.stop)

    async def play(self, turns, conf=None, transport=answer):
        requests = []

        async def ask(messages, images, tools, choice):
            requests.append((messages, images, tools, choice))
            text = turns[len(requests) - 1]
            if isinstance(text, Exception):
                raise text
            await asyncio.sleep(0)
            return sample(text), "stop"

        session = Session(self.doc, conf or self.conf, ask, httpx.MockTransport(transport))
        result = await asyncio.get_running_loop().run_in_executor(
            self.pool, session.run, "question", asyncio.get_running_loop()
        )
        return result, requests

    def test_xml_types_and_hidden_calls(self):
        msg = action(
            call("store", pages=[2])
            + sample(call("search", query="a b", top_k=2) + call("read_page", pages=[1, 0]))
        )
        calls = msg["tool_calls"]
        self.assertEqual(len(calls), 2)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"query": "a b", "top_k": 2})
        self.assertEqual(json.loads(calls[1]["function"]["arguments"]), {"pages": [1, 0]})
        self.assertFalse(action(sample("draft")).get("tool_calls"))
        self.assertFalse(action("thinking " + call("store", pages=[1])).get("tool_calls"))
        self.assertFalse(action(sample(call("store", pages=[1]) + "junk")).get("tool_calls"))

    async def test_isolation_repeated_images_and_reasoner(self):
        async def one(i):
            return await self.play(
                [
                    call("read_page", pages=[i, 0]),
                    call("read_page", pages=[0]),
                    call("store", pages=[i]),
                    call("call_reasoner", scope="all"),
                ]
            )

        for i, (result, requests) in enumerate(await asyncio.gather(one(1), one(2)), 1):
            self.assertEqual(result["submitted"], [i])
            self.assertEqual(result["stop"], "reasoner_answerable")
            self.assertEqual([len(r[1]) for r in requests], [0, 2, 3, 3])
            self.assertEqual([Path(p).stem for p in requests[-1][1]], [f"page_{i}", "page_0", "page_0"])
            self.assertNotIn("block_id", str(requests[-1][0]))
            self.assertEqual(len(result["actions"]), 4)
        self.assertEqual(self.rank.call_count, 2)

    async def test_same_turn_rejection_correction_controller(self):
        turns = [call("read_page", pages=[2]) + call("store", pages=[2]), "draft", call("store", pages=[2])]
        result, requests = await self.play(turns, dict(self.conf, max_rounds=5, late_store_round=False))
        self.assertIn("invalid_evidence_pages", str(requests[1][0]))
        self.assertEqual(requests[2][3]["function"]["name"], "store")
        self.assertEqual(result["submitted"], [2])
        self.assertEqual(result["controller"], 1)
        self.assertEqual(len(result["actions"]), 3)

    async def test_last_submission_and_context(self):
        def more(request):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps({"status": "insufficient", "missing": ["need more"]})
                            },
                            "finish_reason": "stop",
                        }
                    ]
                },
            )

        result, _ = await self.play(
            [
                call("read_page", pages=[1, 2]),
                call("store", pages=[1]),
                call("call_reasoner", scope="all"),
                call("store", pages=[2]),
                Failure("context_limit", "stop"),
            ],
            transport=more,
        )
        self.assertEqual(result["submitted"], [1])
        self.assertEqual(len(result["actions"]), 4)
        self.assertEqual(result["stop"], "context_limit")
        self.assertEqual(f2([1, 1], [1, 2]), 5 / 9)
        self.assertEqual(f2([], [1]), 0)

    async def test_no_reward_on_service_failure(self):
        self.rank.side_effect = Failure("retrieval_error", "offline")
        with self.assertRaisesRegex(RuntimeError, "retrieval_error"):
            await self.play([])

    async def test_actual_fifteen_round_controller(self):
        turns = [call("search", query="details")] * 11 + [
            call("read_page", pages=[1]),
            call("store", pages=[1]),
        ]
        result, requests = await self.play(turns)
        self.assertEqual(requests[11][3]["function"]["name"], "read_page")
        self.assertEqual(requests[12][3]["function"]["name"], "store")
        self.assertEqual(
            requests[12][2][0]["function"]["parameters"]["properties"]["pages"]["items"]["enum"], [1]
        )
        self.assertEqual(result["controller"], 1)
        self.assertEqual(result["submitted"], [1])
        self.assertEqual(len(result["actions"]), 13)
