"""One independent DocScope trajectory through the native C8192 Agent."""

import json
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

import httpx

from agent.client import Client, Failure
from agent.config import defaults
from agent.logging import Audit
from agent.loop import Agent
from training.docscope_grpo.prepare import BASE, D


def config(port: int, search_port: int, index_id: str):
    cfg = defaults()
    for key in ("images_dir", "crop_root", "captions"):
        del cfg[key]  # data.documents provides validated DocScope pages and crops.
    cfg.update(
        model_path=str(BASE),
        data_dir=str(D),
        samples=str(D / "benchmark.json"),
        blocks=str(D / "stage2_blocks_cache.jsonl"),
        initial_search=True,
        controller_final_reasoner=True,
        late_store_round=True,
        reasoner_v5c=True,
        locator_prompt="locator_v2.txt",
        locator_thinking_token_budget=4096,
        colembed={"url": f"http://127.0.0.1:{search_port}", "index_id": index_id},
    )
    cfg["server"].update(
        gpu_memory_utilization=0.9,
        mm_processor_cache_gb=3,
        max_num_batched_tokens=4096,
        enable_prefix_caching=True,
    )
    del cfg["roles"]["extractor"]
    for role in cfg["roles"].values():
        role.update(url=f"http://127.0.0.1:{port}/v1", model="longdoc-qwen35")
    cfg["roles"]["locator"].update(temperature=0.8, top_p=1.0, top_k=-1)
    return cfg


def seed(index, rollout_id):
    """Use the same seed spacing as the GRPO sampler, reserving 20 turns per replica."""
    if not 0 <= rollout_id < 8 or index < 0:
        raise ValueError("Invalid trajectory index")
    return 42 + 1000 * index + 20 * rollout_id


class SamplingClient(Client):
    def __init__(self, cfg, audit, base_seed):
        super().__init__(cfg, audit)
        self.next_seed = base_seed

    def request_body(self, role, messages, tools=None, *, tool_choice=None):
        body = super().request_body(role, messages, tools, tool_choice=tool_choice)
        if role == "locator":
            spec = self.config["roles"][role]
            body.update(
                seed=self.next_seed,
                **{k: spec[k] for k in ("temperature", "top_p", "top_k")},
            )
            # Client.complete builds the body once and reuses it on HTTP retries.
            self.next_seed += 1
        return body

    def complete(self, role, *args, **kwargs):
        try:
            return super().complete(role, *args, **kwargs)
        except Failure as exc:
            # vLLM treats the image limit as HTTP 400. Retain this sampled
            # outcome just like a text context limit instead of resampling it.
            limit = self.config["server"]["max_images"]
            if exc.code == "http_400" and f"At most {limit} image(s) may be provided in one prompt." in str(
                exc
            ):
                if role == "locator":
                    self.audit.flags.add("images")
                raise Failure("context_limit", str(exc)) from exc
            raise
        except httpx.HTTPError as exc:
            # Includes premature connection closure not covered by Client's normal retry logic.
            raise Failure("network_error", str(exc)) from exc


def _technical(code):
    # Protocol errors, context/output limits and max_rounds are policy outcomes.
    return code.startswith("http_") or code in {
        "retrieval_error",
        "image_unavailable",
        "timeout",
        "network_error",
        "wall_budget",
        "invalid_response",
        "invalid_response_json",
        "unexpected_finish",
    }


class RolloutAudit(Audit):
    def __init__(self, output, trace):
        super().__init__(output / trace, assets=output / "assets", asset_mode="reference")
        self.tool_seconds = Counter()
        self.flags = set()
        self.active_call = None

    def emit(self, event, **fields):
        if event == "history_checkpoint":
            # Full messages already appear in every request and at session_end.
            return
        if event == "llm_request":
            images = sum(
                part.get("type") == "image_url"
                for message in fields["body"]["messages"]
                if isinstance(message.get("content"), list)
                for part in message["content"]
            )
            fields["image_count"] = images
            if fields["role"] == "locator" and images > 32:
                self.flags.add("images")
        if event == "llm_response" and fields["role"] == "locator":
            usage = fields["response"].get("usage") or {}
            # GRPO reserves a full 1024-token turn before sampling. These are
            # native template token counts, so this is a screening diagnostic.
            if usage.get("prompt_tokens", 0) + 1024 > 32768:
                self.flags.add("context")
            if usage.get("completion_tokens", 0) > 1024:
                self.flags.add("completion")
        if event == "llm_error" and fields["role"] == "locator" and fields["error"]["code"] == "context_limit":
            self.flags.add("context")
        if event == "tool_result":
            if self.active_call is not None:
                started, arguments = self.active_call
                fields.update(seconds=time.monotonic() - started, arguments=arguments)
            if "seconds" in fields:
                self.tool_seconds[fields["name"]] += fields["seconds"]
            error = fields["outcome"].get("error")
            if error and _technical(error["code"]):
                super().emit(event, **fields)
                # Native initial search can otherwise continue after a failure.
                # Never accept an answer produced with a missing observation.
                raise Failure(error["code"], error["message"])
        return super().emit(event, **fields)


class TimedTools:
    """Delegate all tool behavior, adding timing and raw arguments only to the audit."""

    def __init__(self, tools):
        self.tools = tools

    def __getattr__(self, name):
        return getattr(self.tools, name)

    def execute(self, call, **kwargs):
        args = call["function"].get("arguments")
        try:
            args = json.loads(args)
        except (TypeError, ValueError):
            pass  # the original tool validates and reports malformed arguments
        self.tools.audit.active_call = time.monotonic(), args
        try:
            return self.tools.execute(call, **kwargs)
        finally:
            self.tools.audit.active_call = None


class RolloutAgent(Agent):
    def continue_session(self, messages, tools, rounds, **kwargs):
        return super().continue_session(messages, TimedTools(tools), rounds, **kwargs)


def run(output: Path, row: dict, rollout_id: int, document, cfg: dict):
    if document.doc_id != row["doc_id"]:
        raise ValueError("DocScope document mismatch")
    base_seed = seed(row["index"], rollout_id)
    trace = Path("traces") / f"{row['index']:04d}-{rollout_id}" / f"{uuid4().hex}.jsonl"
    audit = RolloutAudit(output, trace)
    audit.emit(
        "trajectory_start",
        index=row["index"],
        qid=row["qid"],
        doc_id=row["doc_id"],
        rollout_id=rollout_id,
        seed=base_seed,
    )
    client = SamplingClient(cfg, audit, base_seed)
    try:
        result = RolloutAgent(document, client, audit, cfg).run(row["question"])
    except Failure as exc:
        # Agent.run performs the initial retrieval before its session try/except.
        if not _technical(exc.code):
            raise
        result = {
            "execution_status": "error",
            "stop_reason": exc.code,
            "error": exc.as_dict(),
            "raw_answer": None,
            "rounds": 1,
            "evidence_pages": [],
            "read_pages": [],
            "tool_counts": {"search": 1},
        }
        audit.emit("session_end", result=result, messages=[])
    finally:
        client.close()
    stop = result["stop_reason"]
    return dict(
        **result,
        seed=base_seed,
        trace=str(trace),
        agent_cost=audit.costs(),
        technical_error=stop if _technical(stop) else None,
        tool_seconds=dict(audit.tool_seconds),
        search_seconds=audit.tool_seconds["search"],
        over_grpo_budget=bool(audit.flags),
        grpo_budget_flags=sorted(audit.flags),
    )
