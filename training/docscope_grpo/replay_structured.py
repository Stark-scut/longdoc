"""Replay frozen train/Dev completions. Offline is the default. No policy inference."""

import argparse
import json
from collections import Counter, defaultdict

import httpx

from agent.logging import atomic, read, sha
from training.reasoner_rl.docscope import R, jsonl, lines

from .docscope_pages import ROOT
from .hybrid_reward import decode
from .structured_answers import OUT, solution
from .structured_judge import batch, from_env, score

HISTORY = {
    "lora": ROOT / "lora_zero2_20261218_000918_3452218/D2/trainer/completions.jsonl",
    "full": ROOT
    / "full_llm_zero3_296_20261218_004501_3535569/trainer/completions.jsonl",
}
DEV = R / "output/docscope_dev/qwen35_9b_v5c_n8/generations.jsonl"


def historical(path, refs, dest):
    root = next(p for p in path.parents if (p / "fixed.audit.jsonl").exists())
    audit = list(lines(root / "fixed.audit.jsonl"))
    grouped = defaultdict(list)
    rows, changes = [], []
    last = None
    for item in lines(path):
        if item == last:
            continue
        last = item
        if len(item["completion"]) != 16:
            raise ValueError("Unexpected batch size")
        for text, sol, old in zip(
            item["completion"], item["solution"], item["DocScopeQuantity"], strict=True
        ):
            sol = json.loads(sol)
            index = sol["bench_row"]
            meta = audit[index]
            ref = refs[meta["qid"]]
            if (
                index != meta["bench_row"]
                or ref["question"] != sol["question"]
                or ref["raw_answer"] != sol["gold"]
            ):
                raise ValueError(f"Different historical example {index}")
            rec = score(text, ref)
            old = round(old, 6)
            rec.update(
                old=old, index=ref["index"], bench_row=index, state=meta["state"]
            )
            rows.append(rec)
            grouped[index].append((old, rec["score"]))
            if old != rec["score"]:
                changes.append(
                    dict(
                        **rec,
                        question=ref["question"],
                        raw_gold=sol["gold"],
                        gold=ref["gold"],
                        answer=(decode(text) or {}).get("answer"),
                    )
                )
    if len(grouped) != 1184 or any(len(g) != 4 for g in grouped.values()):
        raise ValueError("Expected 1,184 complete G=4 groups")
    jsonl(dest.with_suffix(".jsonl"), rows)
    jsonl(dest.with_name(dest.name + "_changes.jsonl"), changes)

    def mixed(j):
        return sum(
            len({pair[j] for pair in group}) > 1
            for group in grouped.values()
            if all(pair[j] is not None for pair in group)
        )

    return {
        "n": len(rows),
        "changed": len(changes),
        "old_correct": sum(x["old"] == 1 for x in rows),
        "new_correct": sum(x["score"] == 1 for x in rows),
        "mixed_to_all_correct": sum(
            len({a for a, _ in g}) > 1 and all(b == 1 for _, b in g)
            for g in grouped.values()
        ),
        "newly_correct_units": Counter(
            refs[x["qid"]].get("unit", "other") for x in changes if x["score"] == 1
        ),
        "old_mixed": mixed(0),
        "new_mixed": mixed(1),
        "transitions": Counter(f"{x['old']}->{x['score']}" for x in changes),
        "pending": sum(x["score"] is None for x in rows),
        "routes": Counter(x["route"] for x in rows),
    }


def dev(refs, out, judge, concurrency):
    all_rows = list(lines(DEV))
    if len(all_rows) != 394 * 8 or len(
        {(r["qid"], r["sample_index"]) for r in all_rows}
    ) != len(all_rows):
        raise ValueError("Incomplete Dev generations")
    src = [r for r in all_rows if not refs[r["qid"]]["excluded"]]
    for r in src:
        ref = refs[r["qid"]]
        if (ref["question"], ref["raw_answer"], ref["is_answerable"]) != (
            r["question"],
            r["gold_answer"],
            r["is_answerable"],
        ):
            raise ValueError(f"Different Dev release {r['qid']}")
    results = batch(
        [r["raw_output"] for r in src],
        [solution(refs[r["qid"]]) for r in src],
        judge,
        concurrency,
    )
    for rec, r in zip(results, src, strict=True):
        rec.update(index=refs[r["qid"]]["index"], sample_index=r["sample_index"])
    jsonl(out / "dev.jsonl", results)
    jsonl(
        out / "dev_semantic_review.jsonl",
        (
            dict(
                **x,
                question=r["question"],
                reference=refs[r["qid"]]["gold"],
                prediction=decode(r["raw_output"])["answer"],
            )
            for x, r in zip(results, src, strict=True)
            if x["score"] is None or "judge_key" in x
        ),
    )
    return {
        "n": len(src),
        "questions": len(src) // 8,
        "pending": sum(x["score"] is None for x in results),
        "routes": Counter(x["route"] for x in results),
        "distinct_requests": len({x["judge_key"] for x in results if "judge_key" in x}),
        "conflicts_resolved": len(
            {x["judge_key"] for x in results if "pair_resolution" in x}
        ),
        "answers_with_resolved_pairs": sum("pair_resolution" in x for x in results),
        "distinct_pending": len(
            {x["candidate_key"] for x in results if "candidate_key" in x}
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--online",
        action="store_true",
        help="Enable frozen judge for pending Dev answers",
    )
    mode.add_argument(
        "--cache-only",
        action="store_true",
        help="Rebuild replay_online from saved judge responses without contacting the server",
    )
    parser.add_argument("--concurrency", type=int, default=24)
    args = parser.parse_args()
    out = OUT / (
        "replay_online" if args.online or args.cache_only else "replay_offline"
    )
    path = OUT / "annotations.jsonl"
    if sha(path) != read(OUT / "annotation_manifest.json")["annotations_sha"]:
        raise ValueError("Invalid annotation digest")
    refs = {r["qid"]: r for r in lines(path)}
    result = {"annotations_sha": sha(path)}
    result["judge_mode"] = (
        "cache_only" if args.cache_only else "online" if args.online else "rules_only"
    )
    for key, source in HISTORY.items():
        result[key] = historical(source, refs, out / key)
    with httpx.Client(trust_env=False, timeout=120) as client:
        judge = from_env(client, OUT) if args.online else None
        if judge:
            judge.check_model()
        elif args.cache_only:
            judge = from_env(None, OUT, recover_legacy=True)
        result["dev"] = dev(refs, out, judge, args.concurrency)
    atomic(out / "summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
