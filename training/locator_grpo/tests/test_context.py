"""Check per-run Locator limits on CPU, including multimodal prompt expansion."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from swift.infer_engine.protocol import RequestConfig

from agent.client import Failure
from agent.logging import atomic
from training.locator_grpo import data, locator_rollout, trajectory


class ContextTest(unittest.IsolatedAsyncioTestCase):
    def test_scheduler_loads_selected_docs_and_full_index(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, LOCATOR_RUN=str(root)))
        data.write_rows(root, [{"question": "Q", "doc_id": "used", "qid": "q", "pages": [1]}])
        atomic(root / "pages.json", {"documents": {"used": {}, "other": {}}, "index_id": "full"})
        atomic(
            root / "run.json",
            {
                "prepared": "selection",
                "ports": {"search": 28406, "reason": 28522},
                "devices": {"rollout": [4, 5]},
                "context": 32768,
                "max_images": 32,
            },
        )
        with (
            patch.object(locator_rollout, "documents") as docs,
            patch.object(locator_rollout, "tool_header"),
        ):
            scheduler = locator_rollout.LocatorScheduler(Mock())
        self.addCleanup(scheduler.pool.shutdown)
        docs.assert_called_once_with({"documents": {"used": {}}})
        self.assertEqual(scheduler.cfg["colembed"]["index_id"], "full")
        self.assertEqual((scheduler.context, scheduler.max_images), (32768, 32))

    async def test_image_and_token_boundaries(self):
        tokenizer = Mock()
        tokenizer.encode.return_value = [42]
        tokenizer.decode.return_value = "action"
        self.enterContext(patch.object(trajectory, "constrain"))
        # Each image expands from one placeholder to 512 visual tokens.
        size = 32768 - data.TURN - 32 * (512 - 1)

        async def infer(request, config, pre_infer_hook):
            inputs = {
                "images": [SimpleNamespace(width=1024, height=512)] * len(request.images),
                "input_ids": [1] * size,
            }
            pre_infer_hook({"inputs": inputs, "generation_config": config})
            choice = SimpleNamespace(
                token_ids=[3], logprobs={"content": [{"logprob": -1}]}, finish_reason="stop"
            )
            return SimpleNamespace(choices=[choice], prompt_token_ids=[42] * (size + 32 * (512 - 1)))

        def ask(count, **limits):
            trace = trajectory.Trace(
                SimpleNamespace(tokenizer=tokenizer, infer_async=infer), RequestConfig(), "id", "", **limits
            )
            return trace.ask([{"role": "system", "content": "test"}], ["page.png"] * count, [], "required")

        limits = {"context": 32768, "max_images": 32}
        with self.assertRaisesRegex(Failure, "Too many page images"):
            await ask(17)
        with self.assertRaisesRegex(Failure, "context budget"):
            await ask(16)
        self.assertEqual(await ask(32, **limits), ("action", "stop"))
        with self.assertRaisesRegex(Failure, "Too many page images"):
            await ask(33, **limits)
        size += 1
        with self.assertRaisesRegex(Failure, "context budget"):
            await ask(32, **limits)
