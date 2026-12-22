"""Reuse a frozen Hybrid run. Never append to or rotate the source checkpoints."""

import json
import shutil
from itertools import islice
from pathlib import Path

from agent.logging import atomic, read, sha
from training.reasoner_rl.docscope import lines

from .dev_judge import PROMPT, parse
from .prepare import BASE


def copy_inputs(source, root, batch, *, sharded=True):
    plan = read(source / f"train_b{batch}/plan.json")
    judge = read(source / "judge.json")
    data = read(source / "data.json")
    if (
        plan["batch"] != batch
        or plan["sha256"] != data["sha256"]
        or plan["steps"] * batch != data["rows"] * 4
    ):
        raise ValueError("Source plan does not match frozen data")
    if judge["prompt"] != sha(PROMPT) or judge["command"][judge["command"].index("--model") + 1] != str(BASE):
        raise ValueError("Judge model or prompt changed")
    for name in ("fixed.jsonl", "fixed.audit.jsonl"):
        shutil.copyfile(source / name, root / name)
    if sha(root / "fixed.jsonl") != data["sha256"]:
        raise ValueError("Frozen dataset checksum mismatch")
    questions = [json.loads(r["solution"])["qid"] for r in lines(root / "fixed.jsonl")]
    if len(questions) != data["rows"] or questions != [r["qid"] for r in lines(root / "fixed.audit.jsonl")]:
        raise ValueError("Frozen question order does not match audit")
    if sharded:
        config = read(Path(__file__).with_name("full_fsdp2.json"))
        config["fsdp_config"]["state_dict_type"] = "SHARDED_STATE_DICT"
        atomic(root / "sharded_fsdp2.json", config)
    atomic(root / "data.json", dict(data, source_run=str(source)))
    return data


def copy_cache(source, cache):
    count = 0
    for path in (source / "judge_cache").glob("*.json"):
        obj = read(path)
        if (
            obj["key"] == path.stem
            and obj["finish_reason"] == "stop"
            and obj["decision"]
            and parse(obj["raw"]) == obj["decision"]
        ):
            shutil.copyfile(path, cache / path.name)
            count += 1
    print(f"Copied {count} verified cached decisions from {source}")


def latest_checkpoint(source, batch):
    plan = read(source / f"train_b{batch}/plan.json")
    folder = Path(plan["folders"]["full"])
    if (folder / f"checkpoint-{plan['steps']}/trainer_state.json").is_file():
        raise ValueError("Final checkpoint already exists. Verify it before retraining.")
    candidates = [p for p in folder.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()]
    for path in sorted(candidates, key=lambda p: int(p.name.split("-")[-1]), reverse=True):
        try:
            step = int(path.name.split("-")[-1])
            state = read(path / "trainer_state.json")
            if not (0 < step == state["global_step"] < state["max_steps"] == plan["steps"]):
                continue
            files = ["scheduler.pt", *(f"rng_state_{i}.pth" for i in range(4))]
            for part in ("pytorch_model_fsdp_0", "optimizer_0"):
                files.append(f"{part}/.metadata")
                files.extend(f"{part}/__{i}_0.distcp" for i in range(4))
            if all((path / name).stat().st_size > 0 for name in files):
                return path
        except (OSError, ValueError, KeyError, TypeError):
            continue
    raise ValueError(f"No complete resumable Full checkpoint in {folder}")


def configure(cmd, root, interval, checkpoint):
    result = cmd.copy()
    for key, value in {
        "--fsdp": root / "sharded_fsdp2.json",
        "--save_only_model": "false",
        "--save_steps": interval,
    }.items():
        result[result.index(key) + 1] = str(value)
    result += ["--save_total_limit", "2", "--callbacks", "docscope_export"]
    if checkpoint:
        result += [
            "--resume_from_checkpoint",
            str(checkpoint),
            "--resume_only_model",
            "false",
            "--ignore_data_skip",
            "false",
        ]
    return result


def copy_prefix(checkpoint, folder):
    """A failed run may contain rollouts beyond its last saved optimizer step."""
    steps = read(checkpoint / "trainer_state.json")["global_step"]
    for name in ("rewards.jsonl", "completions.jsonl", "logging.jsonl"):
        with (checkpoint.parent / name).open() as src, (folder / name).open("x") as dst:
            count = 0
            for i, line in enumerate(islice(src, steps)):
                rec = json.loads(line)
                if name == "rewards.jsonl" and rec["step"] != i:
                    raise ValueError("Non-contiguous reward history")
                if name == "logging.jsonl" and rec["global_step/max_steps"].split("/")[0] != str(i + 1):
                    raise ValueError("Non-contiguous trainer history")
                dst.write(line)
                count += 1
            if count != steps:
                raise ValueError(f"Missing pre-checkpoint records in {name}")
