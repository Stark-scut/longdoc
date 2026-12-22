"""Build T1 or a matched T1+T2 dataset, with same-document BM25 distractors."""

import argparse
import fcntl
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from agent.documents import Document, Page
from agent.logging import atomic, read, sha
from training.reasoner_rl.docscope import jsonl, lines

from .docscope_pages import CANDIDATES, PACK, ROOT, cases
from .prepare import BASE, DATA, SEED, V5C_PROMPT, D, encode
from .quantity_reward import quantity_reward, solution, targets
from .reward import number

LIMIT = 8192


def document(doc_id, entry, blocks, captions):
    pages = {}
    inventory = read(DATA / "inventory" / (doc_id + ".json"))["pages"]
    for i, (item, z) in enumerate(zip(entry["pages"], inventory, strict=True)):
        path = PACK / item["image"]
        if item["page_index"] != i or z["page"] != i or sha(path) != item["sha256"]:
            raise ValueError((doc_id, i))
        ocr = blocks.get((doc_id, i), [])
        if not ocr and not ({"ocr_missing", "empty_page"} & set(z["issues"])):
            raise ValueError(f"OCR changed: {doc_id} {i}")
        crops = {k: Path(c["path"]) for k, c in z["crops"].items()}
        if any(not p.is_file() for p in crops.values()):
            raise ValueError(f"Missing crop: {doc_id} {i}")
        pages[i] = Page(i, path, ocr, crops)
    return Document(doc_id, pages, captions)


def distractor(doc, question, gold, render):
    # Same policy as Full-211: OCR + crop captions for ranking, full pages
    # and OCR + crops for rendering. The query contains no reference answer.
    skipped = Counter()
    for rank, hit in enumerate(doc.search(question, len(doc.pages)), 1):
        page, score = hit["page"], hit["score"]
        if page in gold:
            skipped["gold"] += 1
            continue
        if score <= 0 or not doc.texts[page].strip():
            skipped["no_match"] += 1
            continue
        sample, n = render(gold | {page})
        if sample is not None:
            return (sample, n, page, rank, score), skipped
        skipped[n] += 1
    return None, skipped


def reference(row):
    gold = row["answer"]
    if number(gold) is None:
        targets(gold)
    ref = solution(row["question"], gold)
    trial = json.dumps({"analysis": "check", "status": "answerable", "answer": gold})
    if quantity_reward(trial, ref) != 1:
        raise ValueError(row["id"])
    return ref


def build(args):
    rows = sorted(cases(), key=lambda r: (r["doc"], r["id"]))
    inventory = read(ROOT / "page_inventory.json")
    out = ROOT / ("t1" if args.t1_only else "bm25")
    captions = defaultdict(lambda: defaultdict(str))
    for r in lines(D / "crop_captions.jsonl"):
        captions[r["doc_id"]][r["page"]] += " " + r.get("caption", "")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    wanted = {x["doc"] for x in rows}
    blocks = {
        (r["doc_id"], r["page_num"] - 1): r["blocks"]
        for r in lines(D / "stage2_blocks_cache.jsonl")
        if r["doc_id"] in wanted
    }
    pairs = []
    missing = []
    doc = None
    rank_hist = Counter()
    for i, row in enumerate(rows, 1):
        key = row["doc"]
        entry = inventory[key]
        if doc is None or key != doc.doc_id:
            doc = document(key, entry, blocks, captions[key])
        gold = set(json.loads(row["gold_pages_0based"]))
        ref = reference(row)

        def render(indices, doc=doc, row=row):
            return encode(doc, indices, row["question"], tok, prompt_limit=LIMIT)

        def add(sample, n, pages, *, row=row, key=key, gold=gold, ref=ref, **extra):
            meta = dict(
                qid=row["id"],
                doc_id=key,
                split=row["split"],
                fmt=row["fmt"],
                alignment=row["alignment"],
                gold=sorted(gold),
                pages=sorted(pages),
                state="T1" if pages == gold else "T2",
                est_tokens=n,
                n_images=len(sample["images"]),
                **extra,
            )
            pairs.append((dict(**sample, solution=ref), meta))

        first, n = render(gold)
        if not first or len(first["images"]) != int(row["t1_images"]):
            raise ValueError(
                f"Input mismatch for {row['id']}: {n} vs {row['t1_tokens']}"
            )
        if n != int(row["t1_tokens"]):
            print(
                "Updated token estimate",
                row["id"],
                row["t1_tokens"],
                "->",
                n,
                flush=True,
            )
        add(first, n, gold)
        if not args.t1_only:
            found, skipped = distractor(doc, row["question"], gold, render)
            if found:
                sample, n, page, rank, score = found
                add(
                    sample,
                    n,
                    gold | {page},
                    added_page=page,
                    rank=rank,
                    score=score,
                    skipped=dict(skipped),
                )
                rank_hist[rank] += 1
            else:
                missing.append({"qid": row["id"], "skipped": dict(skipped)})
        if i % 25 == 0:
            print("Questions", i, "rows", len(pairs), flush=True)
    random.Random(SEED).shuffle(pairs)
    rows_file = out / "train.jsonl"
    audit = out / "train.audit.jsonl"
    jsonl(rows_file, (r for r, m in pairs))
    jsonl(audit, (m for r, m in pairs))
    stats = {
        "questions": len(rows),
        "documents": len(wanted),
        "T1": len(rows),
        "T2": len(pairs) - len(rows),
        "rows": len(pairs),
        "no_t2": missing,
        "rank_histogram": dict(rank_hist),
        "seed": SEED,
        "max_tokens": max(m["est_tokens"] for r, m in pairs),
        "max_images": max(m["n_images"] for r, m in pairs),
        "retriever": None if args.t1_only else "bm25",
        "prompt_limit": LIMIT,
        "captions_sha": sha(D / "crop_captions.jsonl"),
        "page_inventory_sha": sha(ROOT / "page_inventory.json"),
        "reward": "docscope_quantity_v2",
        "prompt_sha": sha(V5C_PROMPT),
        "candidate_sha": sha(CANDIDATES),
        "sha": sha(rows_file),
        "audit_sha": sha(audit),
    }
    atomic(out / "manifest.json", stats)
    print(
        out,
        {k: v for k, v in stats.items() if k not in ("no_t2", "rank_histogram")},
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t1-only", action="store_true")
    args = parser.parse_args()
    with (ROOT / "dataset.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build(args)


if __name__ == "__main__":
    main()
