"""Read-only monitoring of Swift's completion log and saved language LoRA adapters."""

import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean

from agent.logging import read, sha
from training.reasoner_rl.docscope import jsonl

from .quantity_reward import quantity_reward
from .reward import unique


def single_object(text):
    """Accept one complete Reasoner object in surrounding prose, never a free-text guess."""
    decoder = json.JSONDecoder(object_pairs_hook=unique)
    found = None
    for match in re.finditer(r"\{", text):
        try:
            obj, end = decoder.raw_decode(text, match.start())
        except (ValueError, RecursionError):
            continue
        if not isinstance(obj, dict) or "status" not in obj:
            continue
        if found is not None:
            return None
        found = text[match.start() : end]
    return found


def quality(row, step):
    """Check the logged reward using the matching protocol."""
    if "DocScopeHybridV2" in row:
        from .structured_training import quality as structured_quality

        return structured_quality(row, step)
    scores = [round(s, 1) for s in row["DocScopeQuantity"]]
    if len(scores) != 16 or [int(n) for n in row["step"]] != [step] * 16:
        raise ValueError(f"Unexpected completion count or step at {step}")
    recovered = insufficient = 0
    for i, (text, ref, score) in enumerate(
        zip(row["completion"], row["solution"], scores, strict=True)
    ):
        if json.loads(ref)["bench_row"] != (step - 1) * 4 + i // 4:
            raise ValueError(f"Unexpected completion order at step {step}")
        if score != quantity_reward(text, ref):
            raise ValueError(f"Reward replay mismatch at step {step}, output {i}")
        if score < 0:
            body = single_object(text)
            if body is not None and quantity_reward(body, ref) == 1:
                recovered += 1
        else:
            obj = json.loads(text.removeprefix("<think>\n\n</think>\n\n"))
            insufficient += obj["status"] == "insufficient"
    correct = scores.count(1)
    return {
        "step": step,
        "strict_correct": correct,
        "recovered_correct": recovered,
        "strict_accuracy": correct / 16,
        "relaxed_accuracy": (correct + recovered) / 16,
        "format_valid_rate": 1 - scores.count(-0.1) / 16,
        "insufficient_rate": insufficient / 16,
        "mixed_group_rate": sum(
            len(set(scores[i : i + 4])) > 1 for i in range(0, 16, 4)
        )
        / 4,
    }


class CompletionTracker:
    """Read each complete line once. Swift may log the final batch twice."""

    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.last = None
        self.rows = []

    def poll(self, *, live=True):
        file = self.path / "trainer/completions.jsonl"
        if not file.exists():
            return
        with file.open("rb") as stream:
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    if not live:
                        raise ValueError("Incomplete final completion record")
                    break
                self.offset += len(line)
                digest = hashlib.sha256(line).digest()
                if digest == self.last:
                    continue
                item = quality(json.loads(line), len(self.rows) + 1)
                self.last = digest
                self.rows.append(item)
                if live:
                    with (self.path / "quality.jsonl").open("a") as out:
                        print(json.dumps(item), file=out)
                    extra = (
                        f"mean_reward={item['mean_reward']:.3f}"
                        if "mean_reward" in item
                        else f"relaxed={item['relaxed_accuracy']:.1%}"
                    )
                    print(
                        f"Step {item['step']} strict={item['strict_accuracy']:.1%} "
                        f"{extra} valid={item['format_valid_rate']:.1%} "
                        f"mixed={item['mixed_group_rate']:.1%}",
                        flush=True,
                    )

    def finish(self, events, logs, checkpoints):
        self.poll(live=False)
        for item, event, log in zip(self.rows, events, logs, strict=True):
            scores = [v for rank in event["ranks"] for v in rank["rewards"]]
            if event["step"] != item["step"] or not math.isclose(
                mean(scores), log["reward"], abs_tol=1e-6
            ):
                raise ValueError("Inconsistent completion and trainer logs")
            item.update(
                mean_length=log["completions/mean_length"],
                clipped_rate=log["completions/clipped_ratio"],
            )
        jsonl(self.path / "quality.jsonl", self.rows)

        def summary(rows):
            return {
                "completions": 16 * len(rows),
                **{
                    k: mean(r[k] for r in rows)
                    for k in (
                        "strict_accuracy",
                        "relaxed_accuracy",
                        "mean_reward",
                        "judged_rate",
                        "partial_rate",
                        "partial_only_rate",
                        "format_valid_rate",
                        "insufficient_rate",
                        "mixed_group_rate",
                        "mean_length",
                        "clipped_rate",
                    )
                    if k in rows[0]
                },
            }

        return {
            "overall": summary(self.rows),
            "by_training_interval": {
                f"{start + 1}-{end}": summary(self.rows[start:end])
                for start, end in zip([0, *checkpoints[:-1]], checkpoints, strict=True)
            },
        }


def verify_adapters(folder: Path, checkpoints):
    """Validate actual PEFT exports on CPU after the GPU processes have exited."""
    import torch
    from safetensors import safe_open

    torch.set_num_threads(2)
    adapters = []
    for step in checkpoints:
        path = folder / f"checkpoint-{step}"
        config = read(path / "adapter_config.json")
        if (config["peft_type"], config["r"], config["lora_alpha"]) != ("LORA", 16, 32):
            raise ValueError(f"Unexpected adapter configuration at {path}")
        if read(path / "trainer_state.json")["global_step"] != step:
            raise ValueError(f"Wrong trainer step in {path}")
        file = path / "adapter_model.safetensors"
        size, updated = 0, False
        with safe_open(file, framework="pt", device="cpu") as tensors:
            for key in sorted(tensors.keys()):
                if ".language_model." not in key or ".lora_" not in key:
                    raise ValueError(f"Unexpected tensor in {path}: {key}")
                tensor = tensors.get_tensor(key)
                if not tensor.isfinite().all():
                    raise ValueError(f"Nonfinite adapter tensor in {path}: {key}")
                size += tensor.numel()
                if ".lora_B." in key and tensor.count_nonzero().item():
                    updated = True
        if size != 43_278_336 or not updated:
            raise ValueError(f"Invalid or unchanged {size}-parameter adapter in {path}")
        adapters.append({"step": step, "checkpoint": str(path), "sha256": sha(file)})
    return adapters
