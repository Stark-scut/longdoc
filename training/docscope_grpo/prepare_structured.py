"""CPU-only construction of v5c inputs from the frozen page budget audit."""

import json
import random
from collections import Counter

from agent.logging import atomic, read, sha
from training.reasoner_rl.docscope import SEED, D, jsonl, lines

from .docscope_pages import ROOT
from .prepare import BASE, V5C_PROMPT, encode
from .prepare_quantity import document
from .structured_answers import OUT, annotate, solution


def build():
    from transformers import AutoTokenizer

    refs = list(lines(OUT / "annotations.jsonl"))
    if (
        refs != annotate()
        or sha(OUT / "annotations.jsonl")
        != read(OUT / "annotation_manifest.json")["annotations_sha"]
    ):
        raise ValueError("Rebuild annotations before generating training inputs")
    refs = sorted(
        (r for r in refs if not r["excluded"]), key=lambda r: (r["doc_id"], r["qid"])
    )
    inventory = read(ROOT / "page_inventory.json")
    previous = {
        (m["qid"], m["state"]): x
        for x, m in zip(
            lines(ROOT / "bm25/train.jsonl"),
            lines(ROOT / "bm25/train.audit.jsonl"),
            strict=True,
        )
    }
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    blocks = {
        (r["doc_id"], r["page_num"] - 1): r["blocks"]
        for r in lines(D / "stage2_blocks_cache.jsonl")
    }
    pairs = []
    doc = None
    for i, ref in enumerate(refs):
        key = ref["doc_id"]
        if doc is None or key != doc.doc_id:
            doc = document(key, inventory[key], blocks, {})
        states = [("T1" if ref["is_answerable"] else "U", ref["pages"], ref["tokens"])]
        if ref["extra_page"] is not None:
            states.append(
                ("T2", sorted(ref["pages"] + [ref["extra_page"]]), ref["t2_tokens"])
            )
        for state, pages, expected in states:
            # Only question and evidence pages are supplied to the policy.
            x, n = encode(doc, pages, ref["question"], tok, prompt_limit=8192)
            if (
                not x
                or n != expected
                or (state != "T2" and len(x["images"]) != ref["images"])
            ):
                raise ValueError((ref["index"], state, n, expected))
            if ref["old598"]:
                old = previous.pop((ref["qid"], state))
                if x["messages"] != old["messages"] or x["images"] != old["images"]:
                    raise ValueError(f"Old input changed at {ref['qid']}")
            meta = {
                "qid": ref["qid"],
                "index": ref["index"],
                "doc_id": key,
                "split": ref["split"],
                "kind": ref["kind"],
                "state": state,
                "gold": ref["pages"],
                "pages": pages,
                "est_tokens": n,
                "n_images": len(x["images"]),
            }
            pairs.append((x, solution(ref), meta))
        if (i + 1) % 100 == 0:
            print("Checked", i + 1, "questions", len(pairs), "inputs", flush=True)
    counts = Counter(m["state"] for _, _, m in pairs)
    if previous or counts != {"T1": 892, "T2": 869, "U": 70}:
        raise ValueError((len(previous), counts))
    rng = random.Random(SEED)
    rng.shuffle(pairs)
    total = len(pairs)
    pairs.append(pairs[0])
    # No two representations of the same question within a synchronous step.
    for start in range(0, len(pairs), 4):
        seen = set()
        for i in range(start, start + 4):
            if pairs[i][2]["qid"] in seen:
                j = next(
                    j for j in range(start + 4, total) if pairs[j][2]["qid"] not in seen
                )
                pairs[j], pairs[i] = pairs[i], pairs[j]
            seen.add(pairs[i][2]["qid"])
    output = OUT / "bm25"
    jsonl(
        output / "fixed.jsonl",
        (
            dict(**x, solution=json.dumps(dict(**ref, bench_row=i), ensure_ascii=False))
            for i, (x, ref, _) in enumerate(pairs)
        ),
    )
    jsonl(
        output / "fixed.audit.jsonl",
        (
            dict(**meta, bench_row=i, padding=i >= total)
            for i, (_, _, meta) in enumerate(pairs)
        ),
    )
    report = {
        "states": counts,
        "seed": SEED,
        "steps": len(pairs) // 4,
        "rows": len(pairs),
        "questions": len(refs),
        "groups_per_step": 4,
        "generations_per_group": 4,
        "padding_source_line": 1,
        "old_inputs_matched": 2 * sum(r["old598"] for r in refs)
        - sum(r["old598"] and r["extra_page"] is None for r in refs),
        "max_tokens": max(m["est_tokens"] for _, _, m in pairs),
        "max_images": max(m["n_images"] for _, _, m in pairs),
        "fixed_sha": sha(output / "fixed.jsonl"),
        "audit_sha": sha(output / "fixed.audit.jsonl"),
        "annotations_sha": sha(OUT / "annotations.jsonl"),
        "prompt_sha": sha(V5C_PROMPT),
        "ocr_sha": sha(D / "stage2_blocks_cache.jsonl"),
        "inventory_sha": sha(ROOT / "page_inventory.json"),
    }
    atomic(output / "manifest.json", report)
    print(report)


if __name__ == "__main__":
    build()
