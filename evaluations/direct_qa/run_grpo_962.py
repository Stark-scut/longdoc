"""Score one verified DocScope-962 policy with the frozen C8192 and v5c protocols."""

import argparse
import os
import signal
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import judge_mmlongbench_v11 as v11
import run_grpo_598 as old

from agent import launcher
from agent.logging import atomic, fingerprint, read, sha
from agent.retrieval import check_service
from training.docscope_grpo.pair_962 import EVAL_GPUS, FINAL, verified
from training.docscope_grpo.structured_answers import OUT
from training.docscope_grpo.structured_judge import MODEL, URL, Judge
from training.reasoner_rl.docscope import lines

TUNNEL = os.getenv("COLEMBED_URL", old.p0.TUNNEL).rstrip("/")
JUDGE = os.getenv("DOCSCOPE_JUDGE", URL).rstrip("/")
ALIAS = os.getenv("DOCSCOPE_JUDGE_MODEL", MODEL)
STEPS = FINAL


def check_list_judge(client):
    """Exercise the failed step-23 payload without seeding any training verdict."""
    ref = next(r for r in lines(OUT / "annotations.jsonl") if r["index"] == 542)
    gold = ref["gold"][1:]
    pred = [gold[0].replace("or SEC", "or Original SEC")]
    with TemporaryDirectory(prefix="docscope-judge-check-") as tmp:
        judge = Judge(client, tmp, url=JUDGE, model=ALIAS, delays=(0, 1))
        try:
            pairs, info = judge(ref, gold, pred)
        except RuntimeError as exc:
            failure = next((Path(tmp) / "failures").glob("*.json"), None)
            if failure is None:
                raise
            raise ValueError(
                f"List Judge check failed: {read(failure)['failures']}"
            ) from exc
        # Both a valid link and an empty matching are permissible.
        print("List Judge OK (step 23 probe)", pairs, "retries", info["retries"])


def check_services():
    issues = []
    try:
        with httpx.Client(trust_env=False, timeout=120) as client:
            response = client.get(JUDGE + "/models", timeout=10)
            response.raise_for_status()
            match = next((m for m in response.json()["data"] if m["id"] == ALIAS), None)
            if not match or int(match.get("max_model_len") or 16384) < 11000:
                raise ValueError(
                    f"Expected {ALIAS} with >=11000 context. Available: {response.text[:500]}"
                )
            print("Judge OK", JUDGE, ALIAS)
            check_list_judge(client)
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        issues.append(f"Judge {JUDGE}: {exc}")
    try:
        config = old.p0.baseline_configuration(TUNNEL)["colembed"]
        check_service(config)
        print("ColEmbed OK", TUNNEL, config["index_id"])
    except (ValueError, OSError) as exc:
        issues.append(f"ColEmbed {TUNNEL}: {exc}")
    if issues:
        raise SystemExit(
            "\n".join(issues)
            + "\nCheck cn7 services and SSH forwards on cn5. No jobs started."
        )


def cases_for(task, path):
    """Keep each historical cohort intact. Agent evidence memory is model output."""
    is_gold = task.endswith("_gold")
    template = v11.prompts(v11.PROMPTS)
    if is_gold:
        baseline = old.gold.REFERENCE / "merged.json"
        key, expected, fields = "benchmark_sample_index", 838, v11.MATCH
    else:
        baseline = old.p0.BASELINE / "snapshot/inputs/cases.json"
        key, expected = "_sample_index", 859
        fields = ("doc_id", "question", "answer", "answer_format")
    rows = read(path)
    by_id = {r[key]: r for r in rows}
    ref = {r[key]: r for r in read(baseline)}
    if len(rows) != expected or len(by_id) != expected or by_id.keys() != ref.keys():
        raise ValueError(f"Expected {expected} distinct questions in {path}")
    cases, requests = [], {}
    for idx, r in sorted(by_id.items()):
        if any(r[k] != ref[idx][k] for k in fields):
            raise ValueError(f"{task}: mismatched input #{idx}")
        if not is_gold:
            scoring = r["scoring_status"]
            outcome = r.get("reasoner_outcome")
            if not outcome:
                last = r.get("last_reasoner_result") or {}
                outcome = (
                    "insufficient" if last.get("status") == "insufficient" else "error"
                )
            if scoring not in {"scored", "not_answered", "error"}:
                raise ValueError(f"Unfinished Agent #{idx}")
            r = dict(
                r,
                benchmark_sample_index=idx,
                reasoner_outcome=outcome,
                status={
                    "scored": "complete",
                    "not_answered": "not_answered",
                    "error": "error",
                }[scoring],
            )
        v11.append_case(cases, requests, r, task, idx, template, ALIAS)
    return cases, requests


def merged(root, task):
    mode, kind = task.split("_")
    folder = root / "eval" / task
    return (folder / mode if kind == "gold" else folder) / "merged.json"


def judge(root, task, checkpoint):
    path = merged(root, task)
    official = read(root / "eval" / task / "official.json")
    if official["checkpoint"] != str(checkpoint) or official["merged_sha"] != sha(path):
        raise ValueError("Changed checkpoint or answers after official scoring")
    cases, requests = cases_for(task, path)
    acc = 100 * sum(x["old_score"] for x in cases) / len(cases)
    if abs(official["metrics"]["acc_pct"] - acc) > 1e-6:
        raise ValueError(f"Official score mismatch {acc} vs {official['metrics']}")
    plan = {
        "mode": task,
        "model": ALIAS,
        "base_url": JUDGE,
        "checkpoint": str(checkpoint),
        "generation": v11.GENERATION,
        "prompt_sha256": sha(v11.PROMPTS),
        "source_sha256": sha(path),
        "rows": len(cases),
        "routes": dict(Counter(x["route"] for x in cases)),
        "unique_requests": len(requests),
        "request_set_hash": fingerprint(sorted(requests)),
    }
    output = root / "eval/judge"
    args = argparse.Namespace(
        prepare_only=False, offline=False, base_url=JUDGE, model=ALIAS, concurrency=24
    )
    (result,) = v11.finish(
        args,
        output,
        output / task,
        plan,
        cases,
        requests,
        title=f"DocScope-962 · {task} · checkpoint-{STEPS}",
    )
    atomic(output / task / "result.json", {"plan": plan, "metrics": result})


def evaluate(root, task, checkpoint):
    mode, kind = task.split("_")
    out = root / "eval" / task
    gpu_ids = EVAL_GPUS[task]
    print(task, checkpoint, "GPUs", gpu_ids, flush=True)
    with launcher.interrupt_handler():
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        view, models = old.policy(mode, checkpoint, queue=root / "eval")
        if kind == "gold":
            result = old.run_gold(task, view, models, out=out, gpu_ids=gpu_ids)
        else:
            result = old.run_agent(
                task, view, models, TUNNEL, out=out, steps=STEPS, gpu_ids=gpu_ids
            )
        path = merged(root, task)
        atomic(
            out / "official.json",
            {"checkpoint": str(checkpoint), "merged_sha": sha(path), "metrics": result},
        )


def dry_run(root):
    samples = old.gold.cohort()[0]
    print("Validated archived gold cohort:", len(samples))
    for task, gpus in EVAL_GPUS.items():
        port = old.TASKS[task][1]
        if task.endswith("_agent"):
            opts, config, dedicated = old.agent_plan(
                task,
                root / "eval" / task.split("_")[0] / "model",
                {},
                TUNNEL,
                out=root / "eval" / task,
                steps=STEPS,
                gpu_ids=gpus,
            )
            if [int(opts.gpu_ids), dedicated[0]] != gpus:
                raise ValueError(f"Agent GPU mismatch for {task}")
            launcher.service_plan(config, [[gpus[0]]], [port], dedicated)
        else:
            owners = old.gold.direct.shard_assignments(samples, len(gpus), "document")
            if len(owners) != len(samples) or set(owners) != set(range(len(gpus))):
                raise ValueError(f"Invalid gold sharding for {task}")
        print(task, "GPUs", gpus, "port", port)
    for task, path in [
        ("full_gold", old.gold.REFERENCE / "merged.json"),
        ("full_agent", old.p0.BASELINE / "merged.json"),
    ]:
        cases, requests = cases_for(task, path)
        print(
            task,
            len(cases),
            "archived rows",
            Counter(x["route"] for x in cases),
            len(requests),
            "unique requests; none sent",
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path)
    parser.add_argument("--check-services", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--task", choices=EVAL_GPUS)
    parser.add_argument("--judge", action="store_true")
    args = parser.parse_args()
    if args.check_services:
        return check_services()
    if args.dry_run:
        return dry_run(args.root)
    if not args.root or not args.task:
        parser.error("Use training/docscope_grpo/run_962_pair.sh")
    checkpoint, _ = verified(args.root, args.task.split("_")[0])
    if args.judge:
        return judge(args.root, args.task, checkpoint)
    evaluate(args.root, args.task, checkpoint)


if __name__ == "__main__":
    main()
