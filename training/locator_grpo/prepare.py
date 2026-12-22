"""Prepare 512 DocScope prompts for Locator GRPO with frozen LoRA-962 Gold inference."""

import argparse
import fcntl
import json
import os
import signal
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import httpx

from agent import launcher
from agent.logging import atomic, fingerprint, read, sha
from training.docscope_grpo import hybrid_pair as pair
from training.docscope_grpo import structured_answers
from training.docscope_grpo import structured_judge as sj
from training.reasoner_rl.docscope import jsonl, lines

from . import data, gold_infer, gold_search, reward, selection

FILES = (
    "preparation.json",
    "scores.jsonl",
    "selected.audit.jsonl",
    "fixed.jsonl",
    "gold.json",
    "answers.json",
    "pages.json",
)
DEFAULT = data.OUT / "docscope_512"


def reference(row):
    return structured_answers.solution(
        {k: v for k, v in row.items() if k not in {"n_pages", "t1_full", "t2_full"}}
    )


def inputs(rows, plan, seed):
    files = [
        data.D / "stage2_blocks_cache.jsonl",
        data.R / "agent/prompts/reasoner_v5c.txt",
        *(
            data.R / "agent" / name
            for name in ("documents.py", "evidence.py", "reasoner.py", "reasoner_json_recovery.py")
        ),
        sj.PROMPTS,
        *(Path(m.__file__) for m in (gold_infer, gold_search, reward, selection, sj)),
        data.R / "training/docscope_grpo/hybrid_reward_v2.py",
    ]
    return {
        "schema": "docscope_locator_gold_v1",
        "seed": seed,
        "policy": data.policy(),
        "index_id": plan["index_id"],
        "candidates": fingerprint(rows),
        "sources": {str(f): sha(f) for f in files},
        "versions": {p: version(p) for p in ("vllm", "torch", "transformers")},
    }


def judge_command(port, concurrency):
    cmd = pair.judge_command(port)
    for key, value in {
        "--served-model-name": sj.MODEL,
        "--max-model-len": "16384",
        "--max-num-seqs": str(concurrency),
        "--seed": "0",
        "--chat-template-content-format": "openai",
    }.items():
        cmd[cmd.index(key) + 1] = value
    return cmd + ["--reasoning-parser", "qwen3"]


def judge_pending(root, results, refs, args):
    # The TP=2 server has been shut down. Only the first of its GPUs is needed here.
    ids, port = args.gpus[:1], args.port + 1
    launcher.check_gpus(ids)
    if not launcher.port_available(port):
        raise RuntimeError(f"Judge port {port} is already in use")
    log = root / "servers" / uuid4().hex / "server0/server.log"
    log.parent.mkdir(parents=True)
    jobs = []
    with launcher.interrupt_handler():
        try:
            jobs.append(pair.start(judge_command(port, args.concurrency), ids, log))
            launcher.wait_ready(jobs, [port], {}, 1800, expected_models=[sj.MODEL])
            with httpx.Client(trust_env=False, timeout=120) as client:
                judge = sj.Judge(client, root / "judge-v2", url=f"http://127.0.0.1:{port}/v1")
                judge.check_model()
                return reward.score_answers(results, refs, judge, args.concurrency)
        finally:
            with launcher.cleanup_guard():
                launcher.stop_groups(jobs, signal.SIGTERM, 20)


def score(root, rows, results, args=None):
    refs = [reference(r) for r in rows]
    records = reward.score_answers(results, refs)
    pending = sum(r["score"] is None for r in records)
    if pending:
        if args is None:
            # Offline replay uses the exact inputs, verdicts and validated judge keys.
            if not (root / "judge-v2").is_dir():
                raise ValueError("Missing cached Gold judge decisions")
            records = reward.score_answers(results, refs, sj.Judge(None, root / "judge-v2"))
        else:
            print(f"Hybrid v2 needs the frozen text Judge for {pending} answers.")
            records = judge_pending(root, results, refs, args)
    if [r["qid"] for r in records] != [r["qid"] for r in rows]:
        raise ValueError("Mismatched Gold scores")
    # Cache hits, retries and wall time change during replay.
    return [{k: v for k, v in r.items() if k in {"qid", "score", "route", "judge_key"}} for r in records]


def predictions(root, rows, plan, args=None):
    folder = root / "predictions"
    saved = {}

    def path(row):
        return folder / f"{row['index']}.json"

    def accept(row, result):
        if (
            result["qid"] != row["qid"]
            or result["pages"] != row["pages"]
            or result["status"] not in {"answerable", "insufficient", "protocol_error"}
            or row["qid"] in saved
        ):
            raise ValueError(f"Invalid Gold snapshot for {row['qid']}")
        saved[row["qid"]] = result

    def record(row, result):
        accept(row, result)
        atomic(path(row), {"result": result, "sha256": fingerprint(result)})
        if len(saved) % 24 == 0 or len(saved) == len(rows):
            print(f"Gold completed {len(saved)}/{len(rows)}")

    for row in rows:
        if path(row).is_file():
            cached = read(path(row))
            if cached["sha256"] != fingerprint(cached["result"]):
                raise ValueError(f"Corrupt prediction {path(row)}")
            accept(row, cached["result"])
    pending = [r for r in rows if r["qid"] not in saved]
    if pending:
        if args is None:
            raise ValueError(f"Missing {len(pending)} Gold predictions")
        print(f"Gold cached {len(saved)}, pending {len(pending)}")
        gold_infer.run(root, pending, plan, args.gpus, args.port, args.concurrency, record)
    return [saved[r["qid"]] for r in rows]


def choose(root, rows, plan, seed, args=None):
    results = predictions(root, rows, plan, args)
    score_file = root / "scores.jsonl"
    replay = args is None or score_file.exists()
    records = score(root, rows, results, None if replay else args)
    if replay:
        if list(lines(score_file)) != records:
            raise ValueError("Gold scores differ from offline replay")
    else:
        jsonl(score_file, records)
    scores = {r["qid"]: r["score"] for r in records}
    pool = [r for r in rows if scores[r["qid"]] == 1]
    if len(pool) < selection.QUESTIONS:
        raise ValueError(f"Only {len(pool)} full-credit answers, need 512. See {score_file}")
    if args is None:
        top10 = gold_search.read_top10(root, pool, plan)
    else:
        print(f"Full-credit Gold answers {len(pool)}/{len(rows)}. Scoring ColEmbed top-10.")
        top10 = gold_search.top10(root, pool, plan, args.gpus, args.colembed_url)
    selected, stats = selection.select(rows, scores, seed=seed, top10=top10)
    audit = [
        {
            **{
                k: r[k]
                for k in ("qid", "doc_id", "index", "n_pages", "pages", "kind", "t1_full", "t2_full")
            },
            "bench_row": i,
            "gold_answer_score": scores[r["qid"]],
            "top10": top10[r["qid"]],
            "complete": set(r["pages"]).issubset(top10[r["qid"]]),
        }
        for i, r in enumerate(selected)
    ]
    stats.update(
        reward_mode="joint_v1",
        index_id=plan["index_id"],
        predictions_sha=fingerprint(results),
        top10_sha=fingerprint(top10),
        routes=dict(Counter(r["route"] for r in records)),
        statuses=dict(Counter(r["status"] for r in results)),
    )
    return selected, stats, audit


def load(root):
    """Reconstruct the exact selection without starting a model or contacting a service."""
    return _verify(root, read(root / "summary.json"))


def _verify(root, summary):
    for name in FILES:
        if sha(root / name) != summary["files"][name]:
            raise ValueError(f"Changed prepared file: {name}")
    rows, plan = selection.candidates()
    seed = summary["seed"]
    if read(root / "preparation.json") != inputs(rows, plan, seed):
        raise ValueError("Prepared dataset provenance mismatch")
    selected, stats, audit = choose(root, rows, plan, seed)
    if (
        summary != dict(stats, files=summary["files"])
        or list(lines(root / "selected.audit.jsonl")) != audit
        or read(root / "pages.json") != plan
        or list(lines(root / "fixed.jsonl")) != [data.public_row(i, r) for i, r in enumerate(selected)]
        or read(root / "gold.json") != {r["qid"]: r["pages"] for r in selected}
        or read(root / "answers.json") != {r["qid"]: reference(r) for r in selected}
    ):
        raise ValueError("Inconsistent prepared dataset")
    return selected, plan


def run(args):
    root = args.output.resolve()
    print(f"OUTPUT={root}")
    if args.verify or (not args.dry_run and (root / "summary.json").exists()):
        load(root)
        summary = read(root / "summary.json")
        if not args.verify and args.seed != summary["seed"]:
            raise ValueError("Different seed. Use a fresh --output")
        print("Verified offline", json.dumps(summary["selected"]))
        return

    rows, plan = selection.candidates()
    identity = inputs(rows, plan, args.seed)
    print(
        f"LoRA-962 checkpoint-458, {len(rows)} candidates, "
        f"{len({r['doc_id'] for r in rows})} PDFs, {sum(len(r['pages']) == 1 for r in rows)} single, "
        f"{sum(len(r['pages']) > 1 for r in rows)} multi"
    )
    print(
        f"Reasoner TP=2 on GPUs {args.gpus}, total concurrency {args.concurrency}, port {args.port}. "
        f"Optional Judge on GPU {args.gpus[0]}, port {args.port + 1}. "
        f"ColEmbed: {args.colembed_url or 'local on both GPUs'}"
    )
    if args.dry_run:
        print("CPU preflight passed", identity["versions"])
        return

    os.environ["AGENT_REQUIRE_IDLE"] = "1"
    os.environ.setdefault("AGENT_GPU_WAIT_SECONDS", "60")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / "preparation.json"
        if manifest.exists():
            if read(manifest) != identity:
                raise ValueError("Changed inputs or seed. Use a fresh --output")
        elif any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError("Refusing to overwrite an unrelated directory")
        else:
            atomic(manifest, identity)
        selected, stats, audit = choose(root, rows, plan, args.seed, args)
        data.write_rows(root, selected)
        atomic(root / "answers.json", {r["qid"]: reference(r) for r in selected})
        atomic(root / "pages.json", plan)
        jsonl(root / "selected.audit.jsonl", audit)
        summary = dict(stats, files={f: sha(root / f) for f in FILES})
        _verify(root, summary)
        atomic(root / "summary.json", summary)
    print("Verified offline", json.dumps(stats, indent=2))


def arguments(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpus", type=int, nargs=2, default=[0, 1], metavar=("GPU0", "GPU1"))
    ap.add_argument("--concurrency", type=int, default=48, help="Total in-flight requests")
    ap.add_argument("--output", type=Path, default=DEFAULT)
    ap.add_argument("--port", type=int, default=18531, help="Gold vLLM port. Judge uses the next port")
    ap.add_argument("--seed", type=int, default=42, help="Selection seed")
    ap.add_argument("--colembed-url", help="Optional existing ColEmbed service with the full index")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Validate local metadata only")
    mode.add_argument("--verify", action="store_true", help="Verify the prepared output offline")
    args = ap.parse_args(argv)
    if not 1 <= args.port <= 65534 or not 1 <= args.concurrency <= 4096:
        ap.error("Expected ports in 1..65535 and concurrency in 1..4096")
    if min(args.gpus) < 0 or args.gpus[0] == args.gpus[1]:
        ap.error("Specify two distinct GPU IDs")
    return args


if __name__ == "__main__":
    run(arguments())
