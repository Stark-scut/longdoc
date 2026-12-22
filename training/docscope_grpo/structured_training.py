"""Checks specific to the structured DocScope dataset and frozen reward."""

import json
import math
import os
from pathlib import Path
from statistics import mean

import httpx

from agent.logging import fingerprint, read, sha
from training.reasoner_rl.docscope import jsonl, lines

from .hybrid_reward_v2 import score
from .prepare import V5C_PROMPT
from .structured_answers import OUT, annotate, solution
from .structured_judge import PROMPTS, from_env

SAVE_AT = (296, 458)


def reward_environment(root):
    with httpx.Client(trust_env=False, timeout=120) as client:
        from_env(client, OUT).check_model()
    return {
        "DOCSCOPE_REPORT": str(root),
        "DOCSCOPE_CACHE": os.getenv("DOCSCOPE_CACHE", str(OUT)),
    }


def configure_reward(flags, full_run):
    here = Path(__file__).resolve().parent
    flags[flags.index(str(here / "plugin.py"))] = str(
        here / "docscope_hybrid_v2_plugin.py"
    )
    flags[flags.index("--reward_funcs") + 1] = "docscope_hybrid_v2"
    if full_run:
        if int(flags[flags.index("--max_steps") + 1]) != SAVE_AT[-1]:
            raise ValueError("Unexpected structured training schedule")
        flags[flags.index("--save_steps") + 1] = str(SAVE_AT[0])


def prepare(root, full_run):
    source = OUT / "bm25"
    manifest = read(source / "manifest.json")
    if (
        sha(source / "fixed.jsonl") != manifest["fixed_sha"]
        or sha(source / "fixed.audit.jsonl") != manifest["audit_sha"]
        or sha(OUT / "annotations.jsonl") != manifest["annotations_sha"]
        or sha(V5C_PROMPT) != manifest["prompt_sha"]
    ):
        raise ValueError("Structured inputs changed. Rebuild and audit first")
    samples, audit = (
        list(lines(source / file)) for file in ("fixed.jsonl", "fixed.audit.jsonl")
    )
    refs = annotate()
    if (
        len(audit) != len(samples)
        or len(samples) != manifest["steps"] * 4
        or len(samples) != 1832
    ):
        raise ValueError("Expected 1832 inputs")
    for i, (x, m) in enumerate(zip(samples, audit, strict=True)):
        ref = refs[m["index"]]
        if (
            m["bench_row"] != i
            or m["qid"] != ref["qid"]
            or ref["excluded"]
            or json.loads(x["solution"]) != dict(**solution(ref), bench_row=i)
            or x["messages"][0]["content"] != V5C_PROMPT.read_text()
            or not x["messages"][1]["content"].startswith(
                "Question: " + ref["question"]
            )
            or len(x["images"]) != m["n_images"]
            or any(not Path(p).is_file() for p in x["images"])
        ):
            raise ValueError(f"Invalid structured row {i}")
    indices = list(range(len(audit)))
    if not full_run:
        # Exercise both resource limits and all routing families in just five steps.
        chosen, seen = [], set()
        for metric in ("est_tokens", "n_images"):
            k = max(
                (i for i in indices if audit[i]["qid"] not in seen),
                key=lambda i: audit[i][metric],
            )
            chosen.append(k)
            seen.add(audit[k]["qid"])
        for kind in (
            "unordered",
            "text",
            "fields",
            "ordered",
            "unanswerable",
            "identifier",
            "date",
            "range",
            "unit_literal",
            "boolean",
            "quantity",
            "text",
            "unordered",
        ):
            k = next(
                (
                    i
                    for i in indices
                    if audit[i]["kind"] == kind and audit[i]["qid"] not in seen
                ),
                None,
            )
            if k is not None:
                chosen.append(k)
                seen.add(audit[k]["qid"])
        for k in indices:
            if len(chosen) == 20:
                break
            if audit[k]["qid"] not in seen:
                chosen.append(k)
                seen.add(audit[k]["qid"])
        indices = chosen
    data, meta = [], []
    for pos, i in enumerate(indices):
        ref = {**json.loads(samples[i]["solution"]), "bench_row": pos}
        data.append({**samples[i], "solution": json.dumps(ref, ensure_ascii=False)})
        meta.append({**audit[i], "bench_row": pos, "source_line": i + 1})
    if any(
        len({r["qid"] for r in meta[i : i + 4]}) != 4 for i in range(0, len(meta), 4)
    ):
        raise ValueError("Two representations of the same question at one step")
    jsonl(root / "fixed.jsonl", data)
    jsonl(root / "fixed.audit.jsonl", meta)
    judge = from_env(None, OUT)
    files = [
        "hybrid_reward_v2.py",
        "hybrid_reward.py",
        "structured_judge.py",
        "quantity_reward.py",
        "docscope_hybrid_v2_plugin.py",
        "structured_answers.py",
        "docscope_labels.py",
    ]
    return {
        "steps": len(data) // 4,
        "source_sha": sha(source / "manifest.json"),
        "prompt_sha": manifest["prompt_sha"],
        "fixed_sha": sha(root / "fixed.jsonl"),
        "audit_sha": sha(root / "fixed.audit.jsonl"),
        "reward_sha": fingerprint(
            [
                *[sha(Path(__file__).with_name(f)) for f in files],
                sha(PROMPTS),
                judge.model,
                judge.version,
            ]
        ),
        "protocol_sha": sha(Path(__file__).with_name("reward.py")),
        "judge_model": judge.model,
        "judge_version": judge.version,
        "judge_url": judge.url,
        "reward": "docscope_hybrid_v2",
    }


def quality(row, step):
    # Offline verification reads the exact cached decisions, never calls the judge.
    judge = from_env(None, OUT)
    if [int(n) for n in row["step"]] != [step] * 16 or len(row["completion"]) != 16:
        raise ValueError(f"Invalid completion count at step {step}")
    scores, routes = [], []
    for i, (text, solution_str, actual) in enumerate(
        zip(row["completion"], row["solution"], row["DocScopeHybridV2"], strict=True)
    ):
        ref = json.loads(solution_str)
        if ref["bench_row"] != (step - 1) * 4 + i // 4:
            raise ValueError(f"Unexpected completion order at step {step}")
        check = score(text, ref, judge)
        if not math.isclose(actual, check["score"], abs_tol=1e-6):
            raise ValueError(f"Hybrid v2 reward mismatch at step {step} item {i}")
        scores.append(check["score"])
        routes.append(check["route"])
    groups = [scores[i : i + 4] for i in range(0, 16, 4)]
    return {
        "step": step,
        "strict_accuracy": scores.count(1) / 16,
        "mean_reward": mean(scores),
        "format_valid_rate": 1 - scores.count(-0.1) / 16,
        "insufficient_rate": routes.count("insufficient") / 16,
        "partial_rate": mean(0 < x < 1 for x in scores),
        "mixed_group_rate": mean(len(set(g)) > 1 for g in groups),
        "partial_only_rate": mean(
            len(set(g)) > 1 and min(g) >= 0 and max(g) < 1 for g in groups
        ),
        "judged_rate": mean(route.endswith("_judge") for route in routes),
    }
