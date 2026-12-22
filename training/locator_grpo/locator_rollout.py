"""ms-swift 4.5 server plugin. The shared scheduler owns no episode state."""

import asyncio
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from swift.infer_engine.protocol import RolloutInferRequest
from swift.rollout.multi_turn import MultiTurnScheduler, multi_turns

from agent.logging import fingerprint, read
from training.locator_grpo.data import (
    BATCH,
    CONTEXT,
    MAX_IMAGES,
    ROLLOUT_SEQS,
    documents,
)
from training.locator_grpo.session import Session, config
from training.locator_grpo.trajectory import Trace, configure_template, tool_header
from training.reasoner_rl.docscope import lines


class LocatorScheduler(MultiTurnScheduler):
    def __init__(self, infer_engine, max_turns=None):
        super().__init__(infer_engine=infer_engine, max_turns=max_turns)
        root = Path(os.environ["LOCATOR_RUN"])
        plan = read(root / "pages.json")
        run = read(root / "run.json")
        self.context = run.get("context", CONTEXT)
        self.max_images = run.get("max_images", MAX_IMAGES)
        if run.get("prepared"):
            # The retrieval service still uses the entire DocScope index.
            selected = {json.loads(row["solution"])["doc_id"] for row in lines(root / "fixed.jsonl")}
            self.docs = documents({"documents": {d: plan["documents"][d] for d in sorted(selected)}})
        else:
            self.docs = documents(plan)
        ports = run["ports"]
        self.cfg = config(ports["search"], ports["reason"], plan["index_id"])
        configure_template(infer_engine.template)
        self.header = tool_header(self.tokenizer)
        # Swift uses the default executor to encode images. Blocking Agent workers
        # must never exhaust that executor while waiting for vLLM.
        self.dp = len(run["devices"]["rollout"])
        workers = min(BATCH, ROLLOUT_SEQS * self.dp)
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="locator")

    async def _probe(self, ids, rank):
        # Swift's infer_async load-balances requests. Pin only the diagnostic
        # request so a stale second replica cannot pass on the first one's result.
        from vllm import SamplingParams

        stream = self.infer_engine.engine.generate(
            {"prompt_token_ids": ids.copy()},
            SamplingParams(max_tokens=8, temperature=0.0, logprobs=0, detokenize=False),
            "probe-" + uuid4().hex,
            data_parallel_rank=rank,
        )
        choice = None
        async for response in stream:
            choice = response.outputs[0]
        if choice is None or not choice.token_ids or not choice.logprobs:
            raise ValueError(f"Missing policy probe for replica {rank}")
        values = [p[i].logprob for p, i in zip(choice.logprobs, choice.token_ids, strict=True)]
        return fingerprint([list(choice.token_ids), values])

    async def async_infer(self, infer_requests, request_config, **kwargs):
        # Measure an independent fixed greedy response after each weight transfer.
        # This request is never returned as a training example.
        prompt = RolloutInferRequest(
            messages=[{"role": "user", "content": "Which page contains the evidence?"}],
            uuid="probe-" + uuid4().hex,
        )
        self.infer_engine.template.set_mode("vllm")
        ids = self.infer_engine.template.encode(prompt, True)["input_ids"]
        signal = await asyncio.gather(*(self._probe(ids, rank) for rank in range(self.dp)))
        copies = Counter()
        batch = []
        for req in infer_requests:
            req = RolloutInferRequest(**req) if isinstance(req, dict) else deepcopy(req)
            row = json.loads(req.data_dict["solution"])["bench_row"]
            req.data_dict["replica"] = copies[row]
            copies[row] += 1
            batch.append(req)
        outputs = await super().async_infer(batch, request_config, **kwargs)
        for out in outputs:
            out.rollout_infos["probe"] = signal
        return outputs

    async def run(self, infer_request, request_config, **kwargs):
        ref = json.loads(infer_request.data_dict["solution"])
        if set(ref) != {"bench_row", "doc_id", "qid"} or not infer_request.uuid:
            raise ValueError("Expected public DocScope identifiers and unique request ID")
        question = infer_request.messages[-1]["content"]
        replica = infer_request.data_dict["replica"]
        rc = deepcopy(request_config)
        rc.seed = 42 + 1000 * ref["bench_row"] + 20 * replica
        trace = Trace(
            self.infer_engine,
            rc,
            infer_request.uuid,
            self.header,
            context=self.context,
            max_images=self.max_images,
        )
        loop = asyncio.get_running_loop()

        def execute():
            session = Session(self.docs[ref["doc_id"]], self.cfg, trace.ask)
            return session.run(question, loop)

        result = await loop.run_in_executor(self.pool, execute)
        return trace.output(ref, dict(result, replica=replica, seed=rc.seed))


multi_turns["docscope_locator"] = LocatorScheduler
