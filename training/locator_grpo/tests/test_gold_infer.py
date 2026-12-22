"""No servers, downloads or accelerators. Exercise the real v5c multimodal request."""

import json
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import httpx
from PIL import Image

from agent.documents import Document, Page
from agent.reasoner import V5C_PROMPT
from training.locator_grpo import gold_infer as gold


class GoldTest(unittest.TestCase):
    def test_one_tp2_service(self):
        cmd = gold.command([0, 1], 18540, 48)

        def arg(flag):
            return cmd[cmd.index(flag) + 1]

        self.assertEqual(cmd.count("vllm.entrypoints.openai.api_server"), 1)
        self.assertEqual(arg("--model"), str(gold.data.MERGED))
        self.assertEqual(arg("--served-model-name"), "longdoc-lora458")
        self.assertEqual(arg("--host"), "127.0.0.1")
        self.assertEqual(arg("--port"), "18540")
        self.assertEqual(arg("--tensor-parallel-size"), "2")
        self.assertEqual(arg("--mm-encoder-tp-mode"), "data")
        self.assertEqual(arg("--max-num-seqs"), "48")
        self.assertEqual(arg("--max-model-len"), "65536")
        self.assertFalse(json.loads(arg("--default-chat-template-kwargs"))["enable_thinking"])
        self.assertGreaterEqual(json.loads(arg("--limit-mm-per-prompt"))["image"]["count"], 12)
        for args in [([0, 0], 18540, 48), ([0], 18540, 48), ([0, 1], 0, 48), ([0, 1], 18540, 0)]:
            with self.assertRaises(ValueError):
                gold.command(*args)

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        image = self.root / "page.png"
        crop = self.root / "crop.png"
        Image.new("RGB", (32, 64), "gray").save(image)
        Image.new("RGB", (32, 32), "red").save(crop)
        self.doc = Document(
            "d",
            {
                0: Page(0, image, [{"block_id": 1, "content": "visible OCR"}], {"1": crop}),
                1: Page(1, image, [{"block_id": 2, "content": "hidden OCR"}], {}),
            },
        )
        self.row = {"doc_id": "d", "qid": "q", "question": "What?", "pages": [0], "gold": "secret"}

    def test_gold_snapshot(self):
        def answer(request):
            self.assertEqual(str(request.url), "http://127.0.0.1:18540/v1/chat/completions")
            body = json.loads(request.content)
            self.assertEqual(body["model"], "longdoc-lora458")
            self.assertEqual((body["temperature"], body["max_tokens"]), (0, 8192))
            self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
            messages = body["messages"]
            self.assertEqual(messages[0]["content"], V5C_PROMPT.read_text())
            self.assertNotIn("secret", str(messages))
            self.assertNotIn("hidden OCR", str(messages))
            parts = messages[1]["content"]
            self.assertEqual(parts[0]["text"], "Question: What?")
            self.assertIn("visible OCR", str(parts))
            self.assertIn("crop block_id=1", str(parts))
            self.assertEqual(sum(p["type"] == "image_url" for p in parts), 2)
            text = json.dumps({"analysis": "ok", "status": "answerable", "answer": ["a", "b"]})
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10},
                },
            )

        record = gold.ask(self.row, self.doc, gold.config(18540), httpx.MockTransport(answer))
        self.assertEqual(record["qid"], "q")
        self.assertEqual(record["pages"], [0])
        self.assertEqual(record["status"], "answerable")
        self.assertEqual(json.loads(record["answer"]), ["a", "b"])
        self.assertEqual(record["usage"]["prompt_tokens"], 100)
        self.assertEqual(record["finish_reason"], "stop")
        self.assertNotIn("base64", str(record))

    def test_protocol_error_distinct_from_service_failure(self):
        def malformed(request):
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "invalid"}, "finish_reason": "stop"}]}
            )

        record = gold.ask(self.row, self.doc, gold.config(18540), httpx.MockTransport(malformed))
        self.assertEqual(record["status"], "protocol_error")
        self.assertIsNone(record["answer"])
        self.assertEqual(record["raw"], "invalid")
        unavailable = Mock(return_value=httpx.Response(503, text="unavailable"))
        with self.assertRaisesRegex(RuntimeError, "http_503"):
            gold.ask(self.row, self.doc, gold.config(18540), httpx.MockTransport(unavailable))
        self.assertEqual(unavailable.call_count, 2)

    def test_bounded_concurrency_and_cleanup(self):
        rows = [dict(self.row, qid=str(i)) for i in range(8)]
        plan = {"documents": {"d": {}, "other": {}}}
        seen = []
        barrier = threading.Barrier(4, timeout=5)

        def ask(row, document, cfg):
            self.assertIs(document, self.doc)
            if int(row["qid"]) < 4:
                barrier.wait()
            return {"qid": row["qid"]}

        def save(row, result):
            self.assertIs(threading.current_thread(), threading.main_thread())
            self.assertEqual(row["qid"], result["qid"])
            seen.append(row["qid"])

        def stub(owner, attr, **kw):
            return self.enterContext(patch.object(owner, attr, **kw))

        proc = Mock()
        proc.poll.return_value = None
        start = stub(gold.pair, "start", return_value=proc)
        stop = stub(gold.launcher, "stop_groups")
        stub(gold.launcher, "port_available", return_value=True)
        stub(gold.launcher, "wait_ready")
        stub(gold.launcher, "check_gpus")
        docs = stub(gold.data, "documents", return_value={"d": self.doc})
        response = stub(gold, "ask", side_effect=ask)
        args = (self.root, rows, plan, [0, 1], 18540, 4, save)
        gold.run(*args)
        self.assertEqual(set(docs.call_args.args[0]["documents"]), {"d"})
        self.assertEqual(sorted(seen), [str(i) for i in range(8)])
        self.assertEqual(start.call_count, 1)
        self.assertEqual(start.call_args.args[1], [0, 1])
        self.assertEqual(stop.call_args.args[0], [proc])
        response.side_effect = RuntimeError("service unavailable")
        with self.assertRaisesRegex(RuntimeError, "service unavailable"):
            gold.run(*args)
        self.assertEqual(stop.call_count, 2)
        self.assertNotEqual(start.call_args_list[0].args[2], start.call_args_list[1].args[2])
