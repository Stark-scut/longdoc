"""Commit one trajectory at a time and publish only a verified, complete run."""

import json
from collections import Counter
from pathlib import Path

from agent.logging import atomic, fingerprint, read, sha
from agent.tools import INITIAL_SEARCH_SOURCE
from training.reasoner_rl.docscope import jsonl, lines

from . import worker
from .retrieval import verify_initial


def trace_file(output, record, i, j):
    path = Path(record["trace"])
    if path.parent != Path("traces") / f"{i:04d}-{j}" or path.suffix != ".jsonl":
        raise ValueError(f"Unexpected trajectory path: {path}")
    return output / path


def validate_trace(output, record, row, j, hits):
    path = trace_file(output, record, row["index"], j)
    expected = {
        "index": row["index"],
        "qid": row["qid"],
        "doc_id": row["doc_id"],
        "rollout_id": j,
        "seed": worker.seed(row["index"], j),
    }
    events = lines(path)
    start = next(events, {})
    if (
        start.get("sequence") != 1
        or start.get("event") != "trajectory_start"
        or any(start.get(k) != v or record.get(k) != v for k, v in expected.items())
    ):
        raise ValueError(f"Trajectory identity mismatch: {path}")
    first = next(events, {})
    if (
        first.get("event") != "tool_result"
        or first.get("sequence") != 2
        or first.get("source") != INITIAL_SEARCH_SOURCE
        or first.get("name") != "search"
        or not first["outcome"]["ok"]
        or [(v["page"], v["score"]) for v in first["outcome"]["result"]]
        != [(v["page"], round(v["score"], 5)) for v in hits]
    ):
        raise ValueError(f"Incorrect initial observation: {path}")
    last = first
    for n, event in enumerate(events, 3):
        if (
            event["sequence"] != n
            or last["event"] == "session_end"
            or (event.get("outcome", {}).get("error") or {}).get("code") == "retrieval_error"
        ):
            raise ValueError(f"Broken trace or failed retrieval: {path}")
        last = event
    if last["event"] != "session_end" or any(record.get(k) != v for k, v in last["result"].items()):
        raise ValueError(f"Inconsistent terminal state: {path}")


def save(output, row, j, result, gpu, hits):
    i = row["index"]
    key = f"{i:04d}-{j}"
    record = dict(result, **row, rollout_id=j, gpu=gpu)
    trace = trace_file(output, record, i, j)
    record["trace_sha256"] = sha(trace)
    if record["technical_error"]:
        atomic(output / "failures" / key / (trace.stem + ".json"), record)
        return None
    validate_trace(output, record, row, j, hits)
    record["initial_hash"] = fingerprint(hits)
    record["record_hash"] = fingerprint(record)
    target = output / "results" / (key + ".json")
    if target.exists():
        raise ValueError(f"Duplicate successful trajectory: {target}")
    atomic(target, record)
    return record


def scan(output, rows, rollouts):
    done = {}
    for path in sorted((output / "results").glob("*.json")):
        record = read(path)
        i, j = record["index"], record["rollout_id"]
        if (
            not 0 <= i < len(rows)
            or not 0 <= j < rollouts
            or path.name != f"{i:04d}-{j}.json"
            or (i, j) in done
            or record["technical_error"] is not None
            or any(record[k] != v for k, v in rows[i].items())
            or record["seed"] != worker.seed(i, j)
            or record["record_hash"] != fingerprint({k: v for k, v in record.items() if k != "record_hash"})
            or record["trace_sha256"] != sha(trace_file(output, record, i, j))
        ):
            raise ValueError(f"Invalid saved trajectory: {path}")
        done[i, j] = record
    return done


def assemble(output, rows, manifest):
    contract = read(output / "manifest.json")
    if (
        contract["index_id"] != manifest["index_id"]
        or list(lines(output / "questions.jsonl")) != rows
        or contract["questions"] != fingerprint(rows)
        or contract["total"] != len(rows) * contract["rollouts"]
    ):
        raise ValueError("Dataset or index changed")
    rollouts = contract["rollouts"]
    cache = verify_initial(output, rows, manifest)
    if cache["settings"] != contract["retrieval"]:
        raise ValueError("ColEmbed settings changed")
    done = scan(output, rows, rollouts)
    for (i, _), record in done.items():
        if record["initial_hash"] != fingerprint(cache["hits"][rows[i]["qid"]]):
            raise ValueError("Initial search changed since sampling")
    total = len(rows) * rollouts
    stats = {
        "complete": len(done) == total,
        "total": total,
        "rollouts": rollouts,
        "saved": len(done),
        "pending": total - len(done),
        "questions": len(rows),
        "stop_reasons": dict(Counter(r["stop_reason"] for r in done.values())),
        "over_grpo_budget": sum(r["over_grpo_budget"] for r in done.values()),
        "manifest_sha256": sha(output / "manifest.json"),
    }
    return stats, [done[key] for key in sorted(done)]


def finish(output, rows, manifest):
    stats, records = assemble(output, rows, manifest)
    if stats["complete"]:
        jsonl(output / "merged.jsonl", records)
        stats["merged_sha256"] = sha(output / "merged.jsonl")
    atomic(output / "summary.json", stats)
    return stats


def check(output, rows, manifest):
    stats, records = assemble(output, rows, manifest)
    if not stats["complete"]:
        raise ValueError(f"{stats['pending']} missing trajectories. Resume with the same launch command.")
    merged = output / "merged.jsonl"
    stats["merged_sha256"] = sha(merged)
    if read(output / "summary.json") != stats or list(lines(merged)) != records:
        raise ValueError("Summary or merged trajectories differ from validated results")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
