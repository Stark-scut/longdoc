"""Use the real local ms-swift serializer, Qwen3.5 processors and GRPO collator on CPU."""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import torch
from swift.infer_engine.protocol import (
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    RequestConfig,
    RolloutOutput,
    UsageInfo,
)
from swift.model import get_processor
from swift.rl_core.data import OnPolicySample
from swift.rlhf_trainers.utils import collate_to_grpo_micro_batch, encode_sample
from swift.template import get_template

from training.locator_grpo import data
from training.locator_grpo.session import Session, config
from training.locator_grpo.tests.test_session import answer, call, sample
from training.locator_grpo.trajectory import (
    Trace,
    check_tokens,
    configure_template,
    restore,
    tool_header,
)


class SwiftTest(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.proc = get_processor(str(data.BASE), model_type="qwen3_5", download_model=False)
        cls.rows, cls.plan = data.select()
        cls.docs = data.documents(cls.plan)

    async def test_real_pipeline(self):
        from concurrent.futures import ThreadPoolExecutor

        pool = self.enterContext(ThreadPoolExecutor(max_workers=2))
        loop = asyncio.get_running_loop()

        def tick():
            self.timer = loop.call_later(0.01, tick)

        tick()
        self.addCleanup(lambda: self.timer.cancel())
        # Cover each PDF, including pages linked to the existing Agent cache.
        for doc_id in self.docs:
            row_index = next(i for i, row in enumerate(self.rows) if row["doc_id"] == doc_id)
            with self.subTest(doc_id=doc_id):
                await self._check_pipeline(row_index, loop, pool)

    async def _check_pipeline(self, row_index, loop, pool):
        row = self.rows[row_index]
        doc = self.docs[row["doc_id"]]
        ref = {"bench_row": row_index, "qid": row["qid"], "doc_id": doc.doc_id}
        local = OnPolicySample(
            messages=[{"role": "user", "content": row["question"]}],
            request_id="req",
            extra={"solution": json.dumps(ref)},
        )
        temp = get_template(self.proc, enable_thinking=True, preserve_thinking=True)
        configure_template(temp)
        temp.set_mode("vllm")
        tok = temp.tokenizer
        raw = [
            sample(call("read_page", pages=[2, 1])),
            sample(call("read_page", pages=[1])),
            sample(call("store", pages=[2])),
            sample(call("call_reasoner", scope="all")),
        ]
        counts = []

        async def infer(req, request_config, pre_infer_hook):
            contents = temp.encode(req, True)
            params = SimpleNamespace(max_tokens=request_config.max_tokens)
            pre_infer_hook({"inputs": contents, "generation_config": params})
            self.assertIn("read_page", params.structured_outputs.structural_tag)
            images = contents.get("images", [])
            counts.append(len(images))
            sizes = iter(im.width * im.height // 1024 for im in images)
            prompt = [
                v
                for v in contents["input_ids"]
                for _ in range(next(sizes) if v == temp.image_token_id else 1)
            ]
            text = raw[len(counts) - 1]
            ids = tok.encode(text, add_special_tokens=False)
            choice = ChatCompletionResponseChoice(
                0,
                ChatMessage("assistant", text),
                "stop",
                {"content": [{"logprob": -0.5} for _ in ids]},
                ids,
            )
            return ChatCompletionResponse(
                "stub",
                [choice],
                UsageInfo(len(prompt), len(ids), len(prompt) + len(ids)),
                id=req.uuid,
                prompt_token_ids=prompt,
            )

        trace = Trace(
            SimpleNamespace(infer_async=infer, tokenizer=tok),
            RequestConfig(max_tokens=1024),
            "req",
            tool_header(tok),
        )
        session = Session(doc, config(1, 2, self.plan["index_id"]), trace.ask, httpx.MockTransport(answer))
        with patch("agent.tools.rank_pages", return_value=[(1, 0.5), (2, 0.3)]):
            result = await loop.run_in_executor(pool, session.run, row["question"], loop)
        self.assertEqual(counts, [0, 2, 3, 3])
        out = trace.output(ref, result)
        self.assertEqual(out.rollout_infos["page_ids"], [2, 1, 1])
        other = next(d for k, d in self.docs.items() if k != doc.doc_id)
        wrong_doc = [str(other.pages[2].image), *trace.images[1:]]
        with (
            patch.object(trace, "images", wrong_doc),
            self.assertRaisesRegex(ValueError, "Unexpected page path"),
        ):
            trace.output(ref, result)
        serialized = out.model_dump_json()
        self.assertNotIn("base64", serialized)
        local.apply_rollout_output(rollout_output=RolloutOutput.model_validate_json(serialized))
        restore(local, self.plan)
        self.assertEqual(local.images, [str(doc.pages[i].image) for i in (2, 1, 1)])
        train = get_template(self.proc, enable_thinking=True, preserve_thinking=True, loss_scale="default")
        configure_template(train)
        train.set_mode("train")
        local.encoded = encode_sample(local, train)
        local.encoded.pop("_extra_kwargs", None)
        inputs, batch = collate_to_grpo_micro_batch(
            [local], train, device=torch.device("cpu"), use_logits_to_keep=True
        )
        check_tokens(local, inputs, batch)
        local.rollout_infos["page_ids"].reverse()
        with self.assertRaisesRegex(ValueError, "Page order"):
            restore(local, self.plan)
        local.rollout_infos["page_ids"].reverse()
        inputs["position_ids"][0, 0, -1] += 1
        with self.assertRaisesRegex(ValueError, "positions"):
            check_tokens(local, inputs, batch)
        inputs["position_ids"][0, 0, -1] -= 1
        self.assertEqual(
            int(batch.completion_mask.sum()), sum(len(tok.encode(t, add_special_tokens=False)) for t in raw)
        )
        batch.completion_mask[0, -1] = False
        with self.assertRaises(ValueError):
            check_tokens(local, inputs, batch)

    async def test_scheduler_group_and_truncated_output(self):
        import os
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from swift.rl_core.grpo_algorithm import score_completions

        from agent.logging import atomic
        from training.locator_grpo import locator_rollout as plugin
        from training.locator_grpo.locator_train import EvidenceReward
        from training.reasoner_rl.docscope import lines

        loop = asyncio.get_running_loop()

        def tick():
            self.timer = loop.call_later(0.01, tick)

        tick()
        self.addCleanup(lambda: self.timer.cancel())
        root = Path(self.enterContext(TemporaryDirectory()))
        data.write_rows(root, self.rows)
        atomic(root / "pages.json", self.plan)
        atomic(root / "run.json", {"ports": {"search": 1, "reason": 2}, "devices": {"rollout": [2, 3]}})
        self.enterContext(patch.dict(os.environ, LOCATOR_RUN=str(root)))
        self.enterContext(patch.object(plugin, "documents", return_value=self.docs))
        self.enterContext(patch("agent.tools.rank_pages", return_value=[(1, 0.6)]))
        self.enterContext(
            patch.object(plugin, "Session", lambda *a: Session(*a, httpx.MockTransport(answer)))
        )
        temp = get_template(self.proc, enable_thinking=True, preserve_thinking=True)
        temp.set_mode("vllm")
        tok = temp.tokenizer
        page = self.rows[0]["pages"][0]

        async def infer(req, rc, pre_infer_hook):
            replica, turn = divmod(rc.seed - 42, 20)
            p = page if replica == 0 else (page + 1) % 10
            text = sample(
                [
                    call("read_page", pages=[p]),
                    call("store", pages=[p]),
                    call("call_reasoner", scope="all"),
                ][turn]
            )
            if replica == 3:
                text = "no tool yet"
            await asyncio.sleep(0.002)
            ids = tok.encode(text, add_special_tokens=False)
            prompt = tok.encode("<think>\n", add_special_tokens=False)
            choice = ChatCompletionResponseChoice(
                0,
                ChatMessage("assistant", text),
                "length" if text == "no tool yet" else "stop",
                {"content": [{"logprob": -1.0} for _ in ids]},
                ids,
            )
            return ChatCompletionResponse(
                "stub",
                [choice],
                UsageInfo(len(prompt), len(ids), len(prompt) + len(ids)),
                id=req.uuid,
                prompt_token_ids=prompt,
            )

        async def gather(tasks, *args):
            return await asyncio.gather(*tasks)

        probed = []

        async def generate(prompt, sampling_params, request_id, *, data_parallel_rank):
            self.assertTrue(prompt["prompt_token_ids"])
            self.assertEqual(sampling_params.temperature, 0)
            self.assertTrue(request_id.startswith("probe-"))
            probed.append(data_parallel_rank)
            token = SimpleNamespace(logprob=-1.0 - data_parallel_rank)
            yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1], logprobs=[{1: token}])])

        engine = SimpleNamespace(
            infer_async=infer,
            tokenizer=tok,
            template=temp,
            _batch_infer_stream=gather,
            engine=SimpleNamespace(generate=generate),
        )
        scheduler = plugin.LocatorScheduler(engine)
        self.addCleanup(scheduler.pool.shutdown)
        self.assertEqual(scheduler.pool._max_workers, 16)
        records = list(lines(root / "fixed.jsonl"))
        samples = [OnPolicySample.from_row(dict(records[0], request_id=f"req{i}")) for i in range(4)]
        reqs = [s.to_infer_request(include_extra=True) for s in samples]
        outputs = await scheduler.async_infer(reqs, RequestConfig(max_tokens=1024))
        self.assertEqual(sorted(probed), [0, 1])
        self.assertEqual(len(set(outputs[0].rollout_infos["probe"])), 2)
        for s, out in zip(samples, outputs, strict=True):
            s.apply_rollout_output(rollout_output=out)
            restore(s, self.plan)
        self.assertEqual([s.rollout_infos["replica"] for s in samples], [0, 1, 2, 3])
        self.assertEqual(
            [s.rollout_infos["page_ids"] for s in samples],
            [[page], [(page + 1) % 10], [(page + 1) % 10], []],
        )
        self.assertEqual(samples[-1].rollout_infos["stop"], "output_truncated")
        self.assertEqual(
            sum(samples[-1].response_loss_mask[0]), len(tok.encode("no tool yet", add_special_tokens=False))
        )
        scores = score_completions(samples, [EvidenceReward()], [None], False, torch.device("cpu"))
        self.assertEqual(scores[:, 0].tolist(), [1.0, 0.0, 0.0, 0.0])

    def test_tool_grammar(self):
        from xgrammar import Grammar
        from xgrammar.testing import _is_grammar_accept_string

        from agent.tools import schemas
        from training.locator_grpo.trajectory import constrain

        params = SimpleNamespace()
        for name, fields in [
            ("search", {"query": "details", "top_k": 2}),
            ("store", {"pages": [1, 2]}),
            ("read_page", {"pages": [1, 2]}),
            ("call_reasoner", {"scope": "all"}),
        ]:
            for choice in ["required", {"type": "function", "function": {"name": name}}]:
                constrain(params, schemas(3), choice)
                grammar = Grammar.from_structural_tag(params.structured_outputs.structural_tag)
                self.assertTrue(
                    _is_grammar_accept_string(
                        grammar, sample(call(name, **fields)).removesuffix("<|im_end|>")
                    )
                )
