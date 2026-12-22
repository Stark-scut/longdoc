"""Check GT coverage and compare v2 to the frozen Dev rollouts and historical Judge."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

from agent.logging import atomic, read, sha

from .dev_judge import DEFAULT_OUT, prepare
from .docscope_pages import ROOT, cases
from .quantity_reward import quantity_reward, solution, targets
from .reward import swift_reward


def audit():
    rows = {r["id"]: r for r in cases()}
    out = ROOT / "bm25"
    coverage = []
    for row in rows.values():
        gold = row["answer"]
        ref = solution(row["question"], gold)

        def score(value, ref=ref):
            return quantity_reward(
                json.dumps(
                    {"analysis": "check", "status": "answerable", "answer": value}
                ),
                ref,
            )

        if score(gold) != 1 or score(gold + " or 0") != 0:
            raise ValueError(row["id"])
        # Keep number formatting, change the first significant digit (including zero).
        wrong = re.sub(r"[0-9]", lambda m: "8" if m[0] == "9" else "9", gold, count=1)
        if score(wrong) != 0:
            raise ValueError((row["id"], wrong))
        if row["current_rule"] == "False":
            vals = targets(gold)
            coverage.append(
                {
                    "qid": row["id"],
                    "split": row["split"],
                    "fmt": row["fmt"],
                    "gold": gold,
                    "canonical_values": " | ".join(
                        str(x.value) + " " + x.unit for x in vals
                    ),
                }
            )
    assert len(coverage) == 177
    historical, _ = prepare(DEFAULT_OUT / "generations.jsonl")
    records = []
    stats = Counter()
    for x in historical:
        row = rows.get(x["qid"])
        if row is None:
            continue
        ref = solution(row["question"], row["answer"])
        score = quantity_reward(x["raw_output"], ref)
        if row["current_rule"] == "True":
            assert score == swift_reward(x["raw_output"], row["answer"])
            stats["legacy_identical"] += 1
            continue
        file = (
            DEFAULT_OUT
            / "judge_qwen35_9b_docscope"
            / "judgments"
            / (x["judge_key"] + ".json")
        )
        judge = read(file)["decision"]["consistent"] if file.exists() else None
        if score < 0:
            stats["invalid_schema"] += 1
        elif judge is None:
            stats["no_cached_judge"] += 1
        else:
            stats[f"rule_{int(score)}_judge_{int(judge)}"] += 1
        records.append(
            {
                "qid": x["qid"],
                "sample": x["sample_index"],
                "reward": score,
                "historical_judge": judge,
                "gold": row["answer"],
                "candidate": x["model_answer"],
                "question": row["question"],
            }
        )
    disagreements = [
        r
        for r in records
        if r["reward"] >= 0
        and r["historical_judge"] is not None
        and bool(r["reward"]) != r["historical_judge"]
    ]
    for name, items in [
        ("extended_gold", coverage),
        ("dev_replay", records),
        ("dev_disagreements", disagreements),
    ]:
        with (out / (name + ".csv")).open("w", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(coverage[0] if name == "extended_gold" else records[0]),
            )
            writer.writeheader()
            writer.writerows(items)
    summary = {
        "questions": len(rows),
        "extra": len(coverage),
        "extra_dev_outputs": len(records),
        "disagreements": len(disagreements),
        "disagreement_questions": len({r["qid"] for r in disagreements}),
        "counts": dict(stats),
        "reward_sha": sha(Path(__file__).with_name("quantity_reward.py")),
    }
    atomic(out / "reward_check.json", summary)
    print(summary)


if __name__ == "__main__":
    audit()
