"""CPU-only verification of the fixed BM25 data and the Swift reward plugin."""

import json
import os
from collections import Counter

from agent.logging import atomic, read, sha
from training.reasoner_rl.docscope import lines

from .docscope_pages import ROOT, cases
from .prepare import BASE, MAX_IMAGES
from .quantity_reward import solution
from .reward import number


def main():
    os.environ.update(
        IMAGE_MAX_TOKEN_NUM="1024", IMAGE_MIN_TOKEN_NUM="4", HF_HUB_OFFLINE="1"
    )
    from swift.model import get_processor
    from swift.template import get_template

    from .plugin import DocScopeQuantity

    folder = ROOT / "bm25"
    manifest = read(folder / "manifest.json")
    assert manifest["sha"] == sha(folder / "train.jsonl") and manifest[
        "audit_sha"
    ] == sha(folder / "train.audit.jsonl")
    data = {x["id"]: x for x in cases()}
    processor = get_processor(str(BASE), model_type="qwen3_5", download_model=False)
    template = get_template(
        processor, enable_thinking=False, max_length=9216, truncation_strategy="delete"
    )
    template.set_mode("transformers")
    scorer = DocScopeQuantity()
    seen = set()
    counts = Counter()
    sizes = []
    for item, meta in zip(
        lines(folder / "train.jsonl"), lines(folder / "train.audit.jsonl"), strict=True
    ):
        qid, state = meta["qid"], meta["state"]
        row = data[qid]
        assert (qid, state) not in seen and state in ("T1", "T2")
        seen.add((qid, state))
        gold = json.loads(row["gold_pages_0based"])
        assert gold == meta["gold"] and meta["doc_id"] == row["doc"]
        if state == "T2":
            assert meta["added_page"] not in gold and meta["score"] > 0
            gold = sorted(gold + [meta["added_page"]])
        assert meta["pages"] == gold and set(item) == {"messages", "images", "solution"}
        ref = solution(row["question"], row["answer"])
        assert item["solution"] == ref
        completion = json.dumps(
            {
                "analysis": "verification",
                "status": "answerable",
                "answer": row["answer"],
            }
        )
        assert scorer([completion, completion + " extra"], [ref, ref]) == [1.0, -0.1]
        assert (
            item["messages"][1]["content"].count("<image>")
            == len(item["images"])
            == meta["n_images"]
            <= MAX_IMAGES
        )
        n_images = len(item["images"])
        encoded = template.encode(item)
        n = len(encoded["input_ids"])
        assert (
            len(encoded["image_grid_thw"]) == n_images
            and n <= 8192
            and 248056 in encoded["input_ids"]
        ), (qid, n)
        sizes.append(n)
        counts[state] += 1
        counts["different_from_estimate"] += int(n != meta["est_tokens"])
        if len(sizes) % 100 == 0:
            print(len(sizes), "max", max(sizes), flush=True)
    assert all((qid, "T1") in seen for qid in data)
    assert len(sizes) == manifest["rows"] and counts["T2"] == manifest["T2"]
    report = {
        "counts": dict(counts),
        "total": len(sizes),
        "max_tokens": max(sizes),
        "sum_tokens": sum(sizes),
        "legacy": sum(number(r["answer"]) is not None for r in data.values()),
        "sha": manifest["sha"],
    }
    atomic(folder / "swift_check.json", report)
    print(report)


if __name__ == "__main__":
    main()
