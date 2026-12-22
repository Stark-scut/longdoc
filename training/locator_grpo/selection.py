"""Select Locator training questions using frozen-Reasoner gold-page scores."""

import random
from collections import Counter, defaultdict

from agent.logging import read, sha
from training.docscope_grpo import index_docscope
from training.docscope_grpo.docscope_pages import PACK
from training.reasoner_rl.docscope import D, lines

from .data import PAIR, SOURCE

QUESTIONS = 512
SINGLE = 224


def _history():
    """Recover full-credit counts from the actual LoRA training order, ignoring padding."""
    root = PAIR / "lora"
    source = read(root / "plan.json")["source"]
    manifest = SOURCE / "bm25/manifest.json"
    if (
        source["steps"] != 458
        or source["reward"] != "docscope_hybrid_v2"
        or sha(manifest) != source["source_sha"]
        or sha(root / "fixed.jsonl") != source["fixed_sha"]
        or sha(root / "fixed.audit.jsonl") != source["audit_sha"]
        or sha(SOURCE / "annotations.jsonl") != read(manifest)["annotations_sha"]
        or sha(D / "benchmark.json") != read(SOURCE / "annotation_manifest.json")["raw_sha"]
    ):
        raise ValueError("Changed DocScope-962 inputs or LoRA training manifest")
    audit = list(lines(root / "fixed.audit.jsonl"))
    scores = defaultdict(list)
    for step, event in enumerate(lines(root / "D2/rewards_v2.jsonl")):
        if event["step"] != step or len(event["rows"]) != 16:
            raise ValueError(f"Invalid LoRA-962 reward batch at step {step}")
        for item in event["rows"]:
            i = item["bench_row"]
            if (
                type(i) is not int
                or not 0 <= i < len(audit)
                or i // 4 != step
                or audit[i]["qid"] != item["qid"]
                or audit[i]["kind"] != item["kind"]
                or type(item["score"]) not in (float, int)
                or not -0.1 <= item["score"] <= 1
            ):
                raise ValueError(f"Mismatched LoRA-962 training reward at row {i}")
            scores[i].append(item["score"])
    if len(audit) != 1832 or any(len(scores[i]) != 4 for i in range(len(audit))):
        raise ValueError("Incomplete LoRA-962 training history")
    history = defaultdict(dict)
    for i, row in enumerate(audit):
        if row["padding"] or row["state"] == "U":
            continue
        qid, state = row["qid"], row["state"]
        if row["bench_row"] != i or state not in {"T1", "T2"} or state in history[qid]:
            raise ValueError(f"Invalid or duplicate LoRA-962 training row {i}")
        history[qid][state] = (row, scores[i].count(1))
    return history


def candidates():
    """Return private annotations and the full DocScope plan for the shared retrieval index."""
    history = _history()
    plan = index_docscope.plan_for(PACK)
    raw = read(D / "benchmark.json")
    rows = []
    for row in lines(SOURCE / "annotations.jsonl"):
        if row["excluded"] or not row["is_answerable"]:
            continue
        qid, doc = row["qid"], row["doc_id"]
        ref = raw[row["index"]]
        pages = sorted({e["page"] - 1 for e in ref["evidences"]})
        length = len(plan["documents"][doc]["pages"])
        trained = history.pop(qid, {})
        expected = {"T1": pages}
        if row["extra_page"] is not None:
            expected["T2"] = sorted([*pages, row["extra_page"]])
        if (
            ref["id"] != qid
            or ref["pdf"]["doc_id_str"] != doc
            or ref["question"] != row["question"]
            or not ref["answer"]["is_answerable"]
            or ref["answer"]["answer_text"] != row["raw_answer"]
            or not pages
            or pages != row["pages"]
            or pages[0] < 0
            or pages[-1] >= length
            or set(trained) != set(expected)
        ):
            raise ValueError(f"Invalid DocScope reference or missing LoRA-962 training row for {qid}")
        for state, (meta, _) in trained.items():
            if (
                meta["index"] != row["index"]
                or meta["doc_id"] != doc
                or meta["gold"] != pages
                or meta["pages"] != expected[state]
            ):
                raise ValueError(f"Mismatched {state} training evidence for {qid}")
        rows.append(
            {
                **row,
                "n_pages": length,
                "t1_full": trained["T1"][1],
                "t2_full": trained["T2"][1] if "T2" in trained else None,
            }
        )
    if (
        history
        or len(rows) != 892
        or len({" ".join(r["question"].casefold().split()) for r in rows}) != 892
    ):
        raise ValueError("Expected 892 distinct answerable questions used in LoRA-962")
    return rows, plan


def _allocate(rows, count, key):
    """Allocate integer quotas proportionally by largest remainder."""
    if not count:
        return
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    quotas = {k: divmod(count * len(v), len(rows)) for k, v in groups.items()}
    extras = count - sum(q for q, _ in quotas.values())
    for i, k in enumerate(sorted(groups, key=lambda k: (-quotas[k][1], k))):
        n = quotas[k][0] + (i < extras)
        if n:
            yield groups[k], n


def _length(row):
    return "35-40" if row["n_pages"] <= 40 else "41-60" if row["n_pages"] <= 60 else "61-100"


def _stable(row):
    return min(row["t1_full"], row["t2_full"] or 0) >= 3


def select(rows, scores, *, seed=42, top10=None):
    """Use full-credit gold-page runs only. Private rows go through data.write_rows before training."""
    ids = {r["qid"] for r in rows}
    if len(ids) != len(rows) or set(scores) != ids:
        raise ValueError("Duplicate questions or incomplete gold-page scores")
    if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in scores.values()):
        raise ValueError("Invalid gold-page answer score")
    eligible = [r for r in rows if scores[r["qid"]] == 1]
    if len(eligible) < QUESTIONS:
        raise ValueError(f"Only {len(eligible)} distinct full-credit gold-page answers, need {QUESTIONS}")
    coverage = {}
    for r in eligible:
        qid = r["qid"]
        if top10 is None:
            coverage[qid] = "unknown"
            continue
        hits = top10.get(qid)
        if (
            not hits
            or len(hits) != 10
            or any(type(i) is not int or not 0 <= i < r["n_pages"] for i in hits)
            or len(set(hits)) != 10
        ):
            raise ValueError(f"Invalid or missing ColEmbed top-10 for {qid}")
        coverage[qid] = "complete" if set(r["pages"]).issubset(hits) else "incomplete"

    rng = random.Random(seed)
    eligible.sort(key=lambda r: r["qid"])
    rng.shuffle(eligible)
    single = [r for r in eligible if len(r["pages"]) == 1]
    multi = [r for r in eligible if len(r["pages"]) > 1]
    n_single = min(len(single), max(SINGLE, QUESTIONS - len(multi)))
    by_doc = defaultdict(list)

    def priority(row):
        return (
            not _stable(row),
            len(by_doc.get(row["doc_id"], ())),
            -row["t1_full"],
            -(row["t2_full"] or 0),
        )

    def stratum(row):
        return _length(row), coverage[row["qid"]]

    for pool, count in ((single, n_single), (multi, QUESTIONS - n_single)):
        for bucket, n in _allocate(pool, count, stratum):
            for subset, quota in _allocate(bucket, n, lambda r: r["kind"]):
                for _ in range(quota):
                    row = min(subset, key=priority)
                    by_doc[row["doc_id"]].append(row)
                    subset.remove(row)

    # Spread each document across distinct four-prompt batches before shuffling.
    groups = list(by_doc.values())
    rng.shuffle(groups)
    ordered = [r for group in groups for r in group]
    steps = QUESTIONS // 4
    batches = [ordered[i::steps] for i in range(steps)]
    rng.shuffle(batches)
    for batch in batches:
        rng.shuffle(batch)
    selected = [r for batch in batches for r in batch]

    def stats(pool):
        singles = sum(len(r["pages"]) == 1 for r in pool)
        return {
            "questions": len(pool),
            "documents": len({r["doc_id"] for r in pool}),
            "single": singles,
            "multi": len(pool) - singles,
            "length": dict(Counter(map(_length, pool))),
            "top10": dict(Counter(coverage[r["qid"]] for r in pool)),
            "kinds": dict(Counter(r["kind"] for r in pool)),
            "t1_t2_both_at_least_3": sum(map(_stable, pool)),
        }

    return selected, {
        "seed": seed,
        "candidates": len(rows),
        "eligible": stats(eligible),
        "selected": stats(selected),
        "quota_adjusted": n_single != SINGLE,
    }
