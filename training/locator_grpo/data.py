"""Small deterministic subset of the existing DocScope page pack."""

import fcntl
import json
import random
from collections import defaultdict
from pathlib import Path
from threading import Lock

from agent.logging import atomic, fingerprint, read, sha
from training.docscope_grpo import index_docscope
from training.docscope_grpo.docscope_pages import PACK
from training.docscope_grpo.prepare import BASE
from training.docscope_grpo.prepare_quantity import document
from training.reasoner_rl.docscope import D, R, jsonl, lines

OUT = R / "output/locator_grpo"
SOURCE = R / "output/docscope_grpo_962"
PAIR = SOURCE / "pair_20261218_154754_872356"
MERGED = PAIR / "eval/lora/model"
ADAPTER = PAIR / "lora/D2/trainer/checkpoint-458"
QUESTIONS = 40
CONTEXT = 16384
MAX_IMAGES = 16
TURN = 1024
BATCH = 16
ROLLOUT_SEQS = 8  # per vLLM replica


def policy():
    info = read(MERGED / "policy.json")
    if (
        Path(info["base"]["path"]) != BASE
        or sha(BASE / "model.safetensors.index.json") != info["base"]["index"]
        or any((BASE / name).stat().st_size != sizes[0] for name, sizes in info["base"]["files"].items())
        or Path(info["lora"]["path"]) != ADAPTER
        or sha(ADAPTER / "adapter_model.safetensors") != info["lora"]["weights"]
        or sha(ADAPTER / "adapter_config.json") != info["lora"]["config"]
    ):
        raise ValueError("Expected the DocScope LoRA-962 checkpoint-458 merge")
    for root in (BASE, MERGED):
        files = set(read(root / "model.safetensors.index.json")["weight_map"].values())
        if not files or not all((root / f).is_file() for f in files):
            raise FileNotFoundError(f"Missing model shard in {root}")
    return fingerprint([info, sha(MERGED / "model.safetensors.index.json")])


def select():
    plan = index_docscope.plan_for(PACK)
    docs = plan["documents"]
    raw = read(D / "benchmark.json")
    grouped = defaultdict(list)
    for item in lines(SOURCE / "annotations.jsonl"):
        key = item["doc_id"]
        if (
            item["excluded"]
            or not item["is_answerable"]
            or not item["pages"]
            or key not in docs
            or len(docs[key]["pages"]) > 40
        ):
            continue
        ref = raw[item["index"]]
        pages = sorted({e["page"] - 1 for e in ref["evidences"]})
        if (
            ref["id"] != item["qid"]
            or ref["pdf"]["doc_id_str"] != key
            or ref["question"] != item["question"]
            or not ref["answer"]["is_answerable"]
            or pages != item["pages"]
            or min(pages) < 0
            or max(pages) >= len(docs[key]["pages"])
        ):
            raise ValueError(item["qid"])
        grouped[key].append({"qid": ref["id"], "doc_id": key, "question": ref["question"], "pages": pages})
    order = sorted(grouped, key=lambda k: (-len(grouped[k]), len(docs[k]["pages"]), k))
    rows = [row for k in order for row in grouped[k]][:QUESTIONS]
    if len({r["qid"] for r in rows}) != QUESTIONS:
        raise ValueError("Insufficient distinct local DocScope rows")
    random.Random(42).shuffle(rows)
    plan["documents"] = {k: docs[k] for k in sorted({r["doc_id"] for r in rows})}
    plan["complete"] = False
    plan["index_id"] = fingerprint({k: v for k, v in plan.items() if k not in {"complete", "index_id"}})
    return rows, plan


def public_row(i, row):
    return {
        "messages": [{"role": "user", "content": row["question"]}],
        "solution": json.dumps({"bench_row": i, "qid": row["qid"], "doc_id": row["doc_id"]}),
    }


def write_rows(root, rows):
    jsonl(root / "fixed.jsonl", (public_row(i, row) for i, row in enumerate(rows)))
    atomic(root / "gold.json", {r["qid"]: r["pages"] for r in rows})


def documents(plan):
    blocks = {
        (r["doc_id"], r["page_num"] - 1): r["blocks"]
        for r in lines(D / "stage2_blocks_cache.jsonl")
        if r["doc_id"] in plan["documents"]
    }
    # The existing image URL cache is process-wide. Serialize only rendering,
    # leaving ColEmbed, Reasoner and async policy generation concurrent.
    lock = Lock()

    def locked(fn):
        def render(pages):
            with lock:
                return fn(pages)

        return render

    result = {}
    for key, entry in plan["documents"].items():
        doc = document(key, entry, blocks, {})
        doc.render_locator = locked(doc.render_locator)
        doc.render = locked(doc.render)
        result[key] = doc
    return result


def index_dir(plan):
    return OUT / "index" / plan["index_id"]


def build_index(plan):
    model = Path(plan["model"]["path"])
    root = index_dir(plan)
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        index_docscope.verify_inputs(PACK, plan, model)
        index_docscope.build(plan, PACK, root, model, batch=4)


if __name__ == "__main__":
    import os

    build_index(read(Path(os.environ["LOCATOR_RUN"]) / "pages.json"))
