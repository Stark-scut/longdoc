"""Analyze a verified DocScope rollout. Only --judge-url enables model requests."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from statistics import fmean

import httpx

from agent.logging import atomic, read, sha
from agent.tools import INITIAL_SEARCH_SOURCE
from training.docscope_grpo import structured_judge
from training.locator_grpo import data, reward
from training.reasoner_rl.docscope import jsonl, lines

STAGES = ("initial", "search", "read", "store", "submitted", "policy")


def coverage(pages, gold):
    if not gold:
        return None
    pages = set(pages)
    hits = len(pages.intersection(gold))
    return {
        "precision": hits / len(pages) if pages else None,
        "recall": hits / len(gold),
        "f2": reward.f2(pages, gold),
    }


def inspect_trace(root, row, ref):
    path = (root / row["trace"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Trace is outside the rollout directory")
    digest = hashlib.sha256()
    initial, searched, calls = set(), set(), []
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            if b'"tool_result"' not in line:
                continue
            event = json.loads(line)
            if event["event"] != "tool_result" or not event["outcome"]["ok"]:
                continue
            result = event["outcome"]["result"]
            if event["name"] == "search":
                hits = {x["page"] for x in result}
                searched.update(hits)
                if event["source"] == INITIAL_SEARCH_SOURCE:
                    initial.update(hits)
            elif event["name"] == "call_reasoner":
                calls.append(
                    {
                        "source": event["source"],
                        "pages": result["_input_pages"],
                        "status": result["status"],
                        "answer": result.get("answer"),
                    }
                )
    if not initial or digest.hexdigest() != row["trace_sha256"]:
        raise ValueError(f"Missing initial search or changed trace {path}")
    last = calls[-1] if calls else None
    if (last and last["answer"]) != row["raw_answer"]:
        raise ValueError(f"Final answer differs from its submission in {path}")
    info = {"qid": row["qid"], "submissions": calls, "submitted": last["pages"] if last else []}
    policy = reward.policy_submission(info)
    gold = ref["pages"] if ref["is_answerable"] else []
    stages = [
        initial,
        searched,
        row["read_pages"],
        row["evidence_pages"],
        info["submitted"],
        policy["pages"] if policy else [],
    ]
    record = {k: row[k] for k in ("index", "qid", "doc_id", "rollout_id", "stop_reason", "over_grpo_budget")}
    record.update(
        is_answerable=ref["is_answerable"],
        gold_pages=len(gold),
        last_source=last and last["source"],
        policy_source=policy and policy["source"],
    )
    record.update({k: coverage(p, gold) for k, p in zip(STAGES, stages, strict=True)})
    return record, info, last, policy


def load(root, summary, refs):
    merged = root / "merged.jsonl"
    count = summary.get("rollouts", 8)
    if (
        summary.get("complete") is not True
        or count < 1
        or summary["total"] != len(refs) * count
        or summary["merged_sha256"] != sha(merged)
    ):
        raise ValueError("Expected a complete, verified rollout and matching references")
    seen, cases = set(), []
    for row in lines(merged):
        ref = refs.get(row["qid"])
        key = row["qid"], row["rollout_id"]
        if (
            ref is None
            or row["technical_error"]
            or key in seen
            or row["rollout_id"] not in range(count)
            or any(row[k] != ref[k] for k in ("index", "doc_id", "question"))
        ):
            raise ValueError(f"Invalid or duplicate rollout {key}")
        seen.add(key)
        cases.append(inspect_trace(root, row, ref))
    if len(cases) != summary["total"]:
        raise ValueError("Missing rollout records")
    return cases


def evaluate(cases, refs, judge, concurrency):
    # Score the final submission and the last Locator-controlled one. The
    # Hybrid v2 batch dispatcher coalesces equal semantic judge requests.
    calls = [
        (call, refs[r["qid"]]) for r, _, last, policy in cases for call in (last, policy) if call is not None
    ]
    verdicts = iter(reward.score_answers([c for c, _ in calls], [r for _, r in calls], judge, concurrency))
    for row, info, last, policy in cases:
        final = next(verdicts) if last else {}
        active = next(verdicts) if policy else {}
        pending = any(v and v["score"] is None for v in (final, active))
        row.update(
            final_answer_score=final.get("score") if last and last["status"] == "answerable" else None,
            last_submission_score=final.get("score"),
            last_route=final.get("route"),
            policy_answer_score=active.get("score"),
            policy_route=active.get("route", "no_submission"),
            last_judge_key=final.get("judge_key"),
            policy_judge_key=active.get("judge_key"),
            pending=pending,
            joint_v1=None,
        )
        if row["gold_pages"] and (not policy or active["score"] is not None):
            # Joint v1 explicitly assigns zero to no submission. Never convert
            # missing references or unresolved answer verdicts into zero.
            row["joint_v1"] = reward.joint_detail(info, refs[row["qid"]]["pages"], active or None)["score"]
        yield row


def group_metrics(rows):
    rows = sorted(rows, key=lambda r: r["rollout_id"])
    group = {
        "qid": rows[0]["qid"],
        "doc_id": rows[0]["doc_id"],
        "n": len(rows),
        "active": sum(bool(r["policy_source"]) for r in rows),
        "over_budget": sum(r["over_grpo_budget"] for r in rows),
        "joint_range": None,
        "nonzero_advantages": None,
        "core": None,
        "first4_core": None,
        "last4_core": None,
        "p_core4": None,
    }
    values = [r["joint_v1"] for r in rows]
    if None in values:
        return group
    # Count the centered rewards in the recorded group, without imputing
    # missing verdicts or treating the offline sample as a GRPO update.
    mean = fmean(values)
    group["nonzero_advantages"] = sum(abs(x - mean) > 1e-8 for x in values)
    # The no-submission rule applies to the joint reward components only.
    keys = [(r["policy_answer_score"] if r["policy_source"] else 0, r["policy"]["recall"]) for r in rows]
    group.update(joint_range=max(values) - min(values), core=len(set(keys)) > 1)
    if len(keys) >= 4:
        same = sum(comb(n, 4) for n in Counter(keys).values())
        group["p_core4"] = 1 - same / comb(len(keys), 4)
    if len(keys) == 8:
        group.update(first4_core=len(set(keys[:4])) > 1, last4_core=len(set(keys[4:])) > 1)
    return group


def report(out, rows, metadata):
    by_qid = defaultdict(list)
    for row in rows:
        by_qid[row["qid"]].append(row)
    groups = [group_metrics(group) for group in by_qid.values()]
    eligible = [g for g in groups if g["joint_range"] is not None]
    scored = [r for r in rows if r["gold_pages"]]
    metrics = (
        {stage: {m: fmean(r[stage][m] for r in scored) for m in ("recall", "f2")} for stage in STAGES}
        if scored
        else {}
    )
    answers = [r["final_answer_score"] for r in rows if r["final_answer_score"] is not None]
    summary = dict(
        metadata,
        trajectories=len(rows),
        questions=len(groups),
        page_eligible=len(scored),
        mean_pages=metrics,
        final_answers_scored=len(answers),
        mean_scored_final_answer=fmean(answers) if answers else None,
        pending_trajectories=sum(r["pending"] for r in rows),
        joint_groups=len(eligible),
        joint_trajectories=sum(g["n"] for g in eligible),
        nonzero_advantages=sum(g["nonzero_advantages"] for g in eligible),
        variable_joint_groups=sum(g["joint_range"] > 1e-8 for g in eligible),
        core_groups=sum(g["core"] for g in eligible),
        all_active_core_groups=sum(g["active"] == g["n"] and g["core"] for g in eligible),
        first4_core_groups=sum(g["first4_core"] is True for g in eligible),
        last4_core_groups=sum(g["last4_core"] is True for g in eligible),
        both4_core_groups=sum(g["first4_core"] is True and g["last4_core"] is True for g in eligible),
    )
    jsonl(out / "scores.jsonl", rows)
    jsonl(out / "groups.jsonl", groups)
    atomic(out / "summary.json", summary)
    print(out / "summary.json", json.dumps(summary))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Verified rollout directory")
    parser.add_argument("--judge-url", help="Existing p2-extract-v3 /v1 endpoint for unresolved answers")
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args(argv)
    if args.concurrency < 1:
        parser.error("Expected positive concurrency")
    root, out = args.output, args.output / "analysis"
    source = data.SOURCE / "annotations.jsonl"
    refs = {r["qid"]: r for r in lines(source)}
    summary = read(root / "summary.json")
    cases = load(root, summary, refs)
    metadata = {"merged_sha256": summary["merged_sha256"], "references_sha256": sha(source)}
    if args.judge_url:
        with httpx.Client(trust_env=False, timeout=120) as client:
            judge = structured_judge.Judge(client, out / "judge-v2", url=args.judge_url)
            judge.check_model()
            rows = list(evaluate(cases, refs, judge, args.concurrency))
        report(out / "judged", rows, dict(metadata, judge=structured_judge.MODEL))
    else:
        report(out / "rules", list(evaluate(cases, refs, None, args.concurrency)), metadata)


if __name__ == "__main__":
    main()
