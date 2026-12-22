"""Build a label-free 1024px DocScope page pack. Run on cn5, CPU only."""

import argparse
import csv
import fcntl
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from agent.logging import atomic, fingerprint, read, sha
from training.reasoner_rl.doc_inputs import LIVE

from .prepare import DATA, D, R

ROOT = R / "output/docscope_grpo_598"
PACK = ROOT / "pages"
CANDIDATES = R / "output/analysis/docscope_answer_types/dev_test_8192_candidates.csv"


def cases():
    raw = {q["id"]: q for q in read(D / "benchmark.json")}
    with CANDIDATES.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 598 or len({r["id"] for r in rows}) != 598:
        raise ValueError("Unexpected DocScope candidate set")
    for r in rows:
        q = raw[r["id"]]
        if (
            q["pdf"]["doc_id_str"] != r["doc"]
            or not q["answer"]["is_answerable"]
            or q["answer"]["answer_text"] != r["answer"]
            or q["question"] != r["question"]
            or q["split"] != r["split"]
            or r["excluded"]
            or sorted({e["page"] - 1 for e in q["evidences"]})
            != json.loads(r["gold_pages_0based"])
        ):
            raise ValueError(r["id"])
    return rows


def pages(doc):
    target = PACK / doc
    target.mkdir(exist_ok=True)
    cached = LIVE / "refs" / (doc + ".json")
    refs = {x["page"]: x for x in read(cached)} if cached.exists() else {}
    result = []
    for i, z in enumerate(read(DATA / "inventory" / (doc + ".json"))["pages"]):
        if (
            z["page"] != i
            or z["source_page"] != i + 1
            or set(z["issues"]) - {"empty_page", "ocr_missing"}
        ):
            raise ValueError((doc, i, z["issues"]))
        path = target / f"page_{i}.png"
        if i in refs:
            old = Path(refs[i]["path"])
            if not path.exists():
                path.symlink_to(old)
            if sha(path) != refs[i]["sha256"]:
                raise ValueError(path)
        elif not path.exists():
            src = Path(z["image"]["path"])
            if sha(src) != z["image"]["sha256"]:
                raise ValueError(src)
            tmp = path.with_suffix(".tmp")
            with Image.open(src) as im:
                img = im.convert("RGB")
                img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                img.save(tmp, "PNG", compress_level=2)
            tmp.replace(path)
        with Image.open(path) as im:
            if max(im.size) > 1024 or im.mode != "RGB":
                raise ValueError(path)
            im.verify()
        result.append(
            {"page_index": i, "image": str(path.relative_to(PACK)), "sha256": sha(path)}
        )
    return doc, {"embedding_file": f"documents/{doc}.safetensors", "pages": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-plan", action="store_true")
    args = parser.parse_args()
    PACK.mkdir(parents=True, exist_ok=True)
    with (ROOT / "pages.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        docs = sorted({q["pdf"]["doc_id_str"] for q in read(D / "benchmark.json")})
        if len(docs) != 273:
            raise ValueError("DocScope PDF set changed")
        entries = {}
        with ProcessPoolExecutor(6) as pool:
            for doc, info in pool.map(pages, docs):
                entries[doc] = info
                if len(entries) % 10 == 0:
                    print("Documents", len(entries), "/", len(docs), flush=True)
        atomic(ROOT / "page_inventory.json", entries)
        print("DocScope", len(entries), sum(len(v["pages"]) for v in entries.values()))
        if not args.index_plan:
            return
        from evaluations.agent.encode_colembed_pages import model_identity
        from training.reasoner_rl.doc_inputs import MODEL

        identity = model_identity(MODEL)
        weights = {name: sha(MODEL / name) for name in identity.pop("weights")}
        content = {
            "format": "colembed-page-index-v1",
            "backend": "transformers",
            "model": identity,
            "weights_sha256": weights,
            "attn_implementation": "flash_attention_2",
            "documents": entries,
        }
        manifest = dict(content, index_id=fingerprint(content), complete=False)
        atomic(PACK / "plan.json", manifest)
        print(
            "DocScope",
            len(entries),
            sum(len(v["pages"]) for v in entries.values()),
            manifest["index_id"],
        )


if __name__ == "__main__":
    main()
