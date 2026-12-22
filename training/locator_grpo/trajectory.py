"""Lossless, append-only Qwen3.5 rollouts and checks on the collated GRPO batch."""

import json
import math
import re
from copy import deepcopy

from swift.infer_engine.protocol import RolloutInferRequest, RolloutOutput
from swift.template.base import MaxLengthError

from agent.client import Failure
from agent.logging import fingerprint
from agent.tools import schemas
from training.locator_grpo.data import CONTEXT, MAX_IMAGES, PACK, TURN


def configure_template(template):
    # The actual sampled im_end is already in the action IDs. Keep only the newline
    # that separates it from the next observation. Do not change the global registry.
    template.template_meta = deepcopy(template.template_meta)
    template.template_meta.chat_sep = ["\n"]
    template.preserve_thinking = True


def tool_header(tokenizer):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "question"}],
        tools=schemas(3),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    start = "<|im_start|>system\n"
    if not prompt.startswith(start) or not prompt.endswith("<think>\n"):
        raise ValueError("Unexpected Qwen3.5 tool template")
    return prompt[len(start) :].split("<|im_end|>", 1)[0] + "\n\n"


def constrain(params, tools, choice):
    from vllm.sampling_params import StructuredOutputsParams
    from xgrammar import get_model_structural_tag

    # Same dynamic allowed set, forced tool and store enumeration as Agent.
    grammar = get_model_structural_tag("qwen_3_5", tools=tools, tool_choice=choice, reasoning=True)
    params.structured_outputs = StructuredOutputsParams(structural_tag=grammar.model_dump_json())


def _observed_pages(messages):
    return [
        int(idx)
        for m in messages
        if m["role"] == "user"
        for idx in re.findall(r"page_index=(\d+)<image>", m["content"])
    ]


class Trace:
    """One instance per request. Only commit a turn after sampling actually finished."""

    def __init__(self, engine, request_config, uid, header, *, context=CONTEXT, max_images=MAX_IMAGES):
        self.engine = engine
        self.uid = uid
        self.config = deepcopy(request_config)
        self.config.max_tokens = min(self.config.max_tokens or TURN, TURN)
        self.config.return_details = self.config.logprobs = True
        self.config.top_logprobs = 0
        self.header = header
        self.context = context
        self.max_images = max_images
        self.prefix = engine.tokenizer.encode("<think>\n", add_special_tokens=False)
        self.tokens, self.masks, self.logps, self.raw, self.turns = [], [], [], [], []

    async def ask(self, messages, images, tools, choice):
        if len(images) > self.max_images:
            raise Failure("context_limit", "Too many page images")
        messages[0]["content"] = self.header + messages[0]["content"]
        previous = [m for m in messages if m["role"] == "assistant"]
        for m, raw in zip(previous, self.raw, strict=True):
            m["content"] = raw
        request = RolloutInferRequest(
            messages=deepcopy(messages), images=images.copy(), uuid=f"{self.uid}-t{len(self.turns)}"
        )
        assistants = [m for m in request.messages if m["role"] == "assistant"]
        for m, ids in zip(assistants, self.tokens, strict=True):
            m["content"] = ids.copy()
        grid = []

        def prepare(kwargs):
            inputs = kwargs["inputs"]
            for im in inputs.get("images", []):
                grid.append([1, im.height // 16, im.width // 16])
            if len(grid) != len(images):
                raise ValueError("Swift lost page images")
            count = len(inputs["input_ids"]) + sum(h * w // 4 - 1 for _, h, w in grid)
            params = kwargs["generation_config"]
            if count + params.max_tokens > self.context:
                raise Failure("context_limit", "Next action would exceed the context budget")
            constrain(params, tools, choice)
            return kwargs

        try:
            rc = deepcopy(self.config)
            if rc.seed is not None:
                rc.seed += len(self.turns)
            response = await self.engine.infer_async(request, rc, pre_infer_hook=prepare)
        except MaxLengthError as exc:
            raise Failure("context_limit", str(exc)) from exc
        except ValueError as exc:
            if "leaves no room for generation" in str(exc):
                raise Failure("context_limit", str(exc)) from exc
            raise
        item = response.choices[0]
        ids = list(item.token_ids or [])
        logps = [p["logprob"] for p in item.logprobs["content"]]
        prompt = response.prompt_token_ids
        if (
            not ids
            or len(logps) != len(ids)
            or not all(map(math.isfinite, logps))
            or not prompt
            or prompt[-len(self.prefix) :] != self.prefix
            or len(prompt) + len(ids) > self.context
        ):
            raise ValueError("Invalid Locator token IDs, prompt prefix, length or logprobs")
        raw = self.engine.tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        self.tokens.append(self.prefix + ids)
        self.masks.append([0] * len(self.prefix) + [1] * len(ids))
        self.raw.append(raw)
        self.logps.append(logps)
        self.turns.append(
            {
                "start": len(prompt),
                "length": len(ids),
                "prompt": fingerprint(prompt),
                "generated": fingerprint(ids),
                "images": len(images),
            }
        )
        self.response = response
        self.messages = messages + [{"role": "assistant", "content": raw}]
        self.images = images
        self.grid = grid
        return raw, item.finish_reason

    def output(self, ref, result):
        self.response.id = self.uid
        # Avoid sending the expanded prompt, redundant token metadata and images over
        # HTTP / torch collectives. Both workers share the verified read-only page pack.
        self.response.prompt_token_ids = None
        self.response.choices[0].logprobs = None
        # read_page supplies the logical ID. image_part resolves symlinks to the
        # original Agent cache, so compare files rather than path strings.
        pages = _observed_pages(self.messages)
        for n, actual in zip(pages, self.images, strict=True):
            expected = PACK / ref["doc_id"] / f"page_{n}.png"
            if not expected.samefile(actual):
                raise ValueError(
                    f"Unexpected page path for {ref['qid']}: expected {expected}, got {actual}"
                )
        info = dict(
            **ref,
            **result,
            request_id=self.uid,
            num_turns=len(self.turns),
            turns=self.turns,
            page_ids=pages,
            grid=self.grid,
        )
        return RolloutOutput(
            response=self.response,
            messages=self.messages,
            response_token_ids=self.tokens,
            response_loss_mask=self.masks,
            rollout_logprobs=self.logps,
            rollout_infos=info,
        )


def restore(sample, plan):
    info = sample.rollout_infos
    ref = json.loads(sample.extra["solution"])
    if info["request_id"] != sample.request_id or any(info[k] != v for k, v in ref.items()):
        raise ValueError("Trajectory / request mismatch")
    pages = plan["documents"][ref["doc_id"]]["pages"]
    indices = info["page_ids"]
    if any(type(i) != int or i < 0 or i >= len(pages) for i in indices) or sum(
        m["content"].count("<image>") for m in sample.messages if m["role"] == "user"
    ) != len(indices):
        raise ValueError("Invalid image references")
    if _observed_pages(sample.messages) != indices:
        raise ValueError("Page order disagrees with read_page observations")
    sample.images = [str(PACK / pages[i]["image"]) for i in indices]


def check_tokens(sample, inputs, batch):
    """Check the actual mask consumed by the loss, including every action and EOS."""
    info = sample.rollout_infos
    ids = inputs["input_ids"][0].tolist()
    expected = [False] * len(ids)
    positions = inputs["position_ids"][:, 0, :].tolist()
    if len(info["turns"]) != len(info["actions"]) or not info["turns"]:
        raise ValueError("Missing Locator actions")
    for t in info["turns"]:
        i = t["start"]
        j = i + t["length"]
        if j > len(ids) or fingerprint(ids[:i]) != t["prompt"] or fingerprint(ids[i:j]) != t["generated"]:
            raise ValueError(f"Rollout / training token mismatch at {i}:{j}")
        # Qwen M-RoPE advances by the longer merged grid edge for each still
        # image, even though that image occupies h*w/4 sequence positions.
        delta = sum(h * w // 4 - max(h, w) // 2 for _, h, w in info["grid"][: t["images"]])
        if any(axis[i:j] != list(range(i - delta, j - delta)) for axis in positions):
            raise ValueError("Incorrect multimodal action positions")
        expected[i:j] = [True] * (j - i)
    mask = batch.completion_mask[0]
    if j != len(ids) or [False] * (len(ids) - len(mask)) + mask.tolist() != expected:
        raise ValueError("Loss mask does not cover precisely the generated Locator tokens")
    lp = batch.rollout_per_token_logps
    if (
        lp is None
        or lp[0][mask].tolist()
        != lp.new_tensor([p for turn in sample.rollout_logprobs for p in turn]).tolist()
    ):
        raise ValueError("Rollout logprobs not aligned to action tokens")
    grid = inputs.get("image_grid_thw")
    if ([] if grid is None else grid.tolist()) != info["grid"]:
        raise ValueError("Inconsistent Qwen image grids")
