"""Adapt the synchronous Agent to one async sampling coroutine per trajectory."""

import asyncio
import json
import re
import time
from collections import Counter
from uuid import uuid4

from agent.client import Client
from agent.config import defaults
from agent.loop import Agent

REASONER = "longdoc-lora458"
CALL = re.compile(r"<tool_call>\s*<function=(\w+)>\s*(.*?)\s*</function>\s*</tool_call>\s*", re.DOTALL)
PARAM = re.compile(r"<parameter=(\w+)>\s*(.*?)\s*</parameter>\s*", re.DOTALL)


def config(search_port, reason_port, index_id):
    cfg = defaults()
    cfg.update(
        initial_search=True,
        controller_final_reasoner=True,
        late_store_round=True,
        locator_prompt="locator_v2.txt",
        reasoner_v5c=True,
        colembed={"url": f"http://127.0.0.1:{search_port}", "index_id": index_id},
    )
    cfg["roles"]["reasoner"].update(url=f"http://127.0.0.1:{reason_port}/v1", model=REASONER)
    return cfg


def action(raw):
    """Only complete Qwen XML calls after the reasoning boundary can execute."""
    _, end, text = raw.partition("</think>")
    text = text.removesuffix("<|im_end|>").removesuffix("<|endoftext|>").strip()
    draft = {"role": "assistant", "content": text if end else ""}
    calls = []
    while text:
        match = CALL.match(text)
        if not match:
            return draft
        name, params = match.groups()
        args = {}
        while params:
            param = PARAM.match(params)
            if not param or param[1] in args:
                return draft
            key, value = param.groups()
            if key in {"pages", "top_k"}:
                try:
                    value = json.loads(value)
                except ValueError:
                    return draft
            args[key] = value
            params = params[param.end() :]
        calls.append(
            {
                "id": "call_" + uuid4().hex,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            }
        )
        text = text[match.end() :]
    if not calls:
        return draft
    return {"role": "assistant", "content": None, "tool_calls": calls}


def f2(submitted, gold):
    pred, target = set(submitted), set(gold)
    if not target:
        raise ValueError("Missing DocScope reference pages")
    return 5 * len(pred & target) / (4 * len(target) + len(pred))


def history(messages):
    """Flatten native tool results like Qwen's template, keeping every image in order."""
    formatted, paths = [], []
    for msg in messages:
        role, content = msg["role"], msg["content"]
        if role == "assistant":
            # The sampler fills in the original token IDs, including reasoning.
            formatted.append({"role": role, "content": None})
            continue
        chunks = []
        for part in content if isinstance(content, list) else [{"type": "text", "text": content}]:
            if part["type"] == "image_url":
                paths.append(part["image_url"]["url"].source["path"])
                chunks.append("<image>")
            elif part["type"] == "text":
                # OCR and snippets are data. Never let them add modality placeholders.
                chunks.append(re.sub(r"<(?=image>|audio>|video>|\|)", "＜", part["text"]))
            else:
                raise ValueError("Unknown Agent message part")
        text = "".join(chunks)
        if role == "tool":
            text = "<tool_response>\n" + text + "\n</tool_response>"
            if formatted[-1]["role"] == "user":
                formatted[-1]["content"] += "\n" + text
                continue
            role = "user"
        formatted.append({"role": role, "content": text})
    return formatted, paths


class Audit:
    def __init__(self):
        self.requests, self.seconds, self.usage, self.failures = (Counter() for _ in range(4))
        self.errors = Counter()
        self.submissions = []
        self.searches = []
        self.search_seconds = 0.0

    def emit(self, event, **kw):
        if event != "tool_result":
            return
        outcome = kw["outcome"]
        if not outcome["ok"]:
            code = outcome["error"]["code"]
            self.errors[code] += 1
            if code.startswith("http_") or code in {
                "retrieval_error",
                "image_unavailable",
                "timeout",
                "network_error",
                "invalid_response_json",
                "invalid_response",
                "unexpected_finish",
                "wall_budget",
            }:
                raise RuntimeError(f"{kw['name']} {code}: {outcome['error']['message']}")
        elif kw["name"] == "call_reasoner":
            self.submissions.append(
                {
                    "source": self.context["source"],
                    "pages": outcome["result"]["_input_pages"],
                    "status": outcome["result"]["status"],
                    "answer": outcome["result"].get("answer"),
                }
            )
        elif kw["name"] == "search":
            self.searches.append([hit["page"] for hit in outcome["result"]])
            self.search_seconds += kw.get("seconds", 0.0)


class Session(Client):
    def __init__(self, document, cfg, ask, transport=None):
        super().__init__(cfg, Audit(), transport)
        self.document, self.ask = document, ask
        self.actions = []

    def complete(self, role, messages, tools=None, *, tool_choice=None, allow_truncated=False):
        if role != "locator":
            return super().complete(
                role, messages, tools, tool_choice=tool_choice, allow_truncated=allow_truncated
            )
        data, paths = history(messages)
        future = asyncio.run_coroutine_threadsafe(
            self.ask(data, paths, tools, tool_choice or self.config["locator_tool_choice"]), self.loop
        )
        try:
            raw, finish = future.result(timeout=max(0.01, self.deadline - time.monotonic()))
        except TimeoutError:
            future.cancel()
            raise RuntimeError("Locator generation timed out")
        message = action(raw)
        self.actions.append([c["function"]["name"] for c in message.get("tool_calls", [])])
        return {"choices": [{"message": message, "finish_reason": finish}]}

    def run(self, question, loop):
        self.loop = loop
        start = time.monotonic()
        try:
            result = Agent(self.document, self, self.audit, self.config).run(question)
        finally:
            self.close()
        if not self.actions or result["stop_reason"] in {"invalid_history", "wall_budget"}:
            raise RuntimeError(f"Invalid rollout: {result['stop_reason']} {result['error']}")
        return {
            "stop": result["stop_reason"],
            "actions": self.actions,
            "stored": result["evidence_pages"],
            "final_status": result["semantic_status"],
            "final_answer": result["raw_answer"],
            "submitted": (result["last_reasoner_result"] or {}).get("_input_pages", []),
            "submissions": self.audit.submissions,
            "searches": self.audit.searches,
            "errors": dict(self.audit.errors),
            "controller": result["controller_fallback_calls"],
            "read": result["read_pages"],
            "initial_search_s": self.audit.search_seconds,
            "reasoner_s": self.audit.seconds["reasoner"],
            "wall_s": time.monotonic() - start,
        }
