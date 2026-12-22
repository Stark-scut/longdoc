"""Freeze native U questions with the original full-resolution related context pages."""

import hashlib
import json

from . import batch_inputs, pilot_inputs, remaining_inputs
from .reward_v3.scoring import digest
from .structure.measure import SOURCE, SOURCE_SHA
from .throughput import inputs

ROOT = batch_inputs.BASE / "unanswerable7468_image_v1"
COUNT = 7468
NAME = "unanswerable.jsonl"


def _check_context(row, raw):
    """Never substitute a gold evidence page, a random negative or an empty prompt."""
    if (
        raw["id"] != row["qid"]
        or raw["answerable"] is not False
        or raw["kind"] != row["kind"]
        or raw["kind"] != "unanswerable"
        or raw["document_id"] != row["document_id"]
        or raw["question"] != row["question"]
        or raw["evidence_pages"] != []
        or sorted(raw["related_context_pages"]) != row["pages"]
        or any(i >= len(raw["images"]) for i in row["pages"])
        or inputs._images(row) != [raw["images"][i] for i in row["pages"]]
    ):
        raise ValueError(f"Invalid native U context for {row['qid']}")


def _source():
    # Reuse the original prompt, tokenizer, release and sampling identity checks.
    _, pilot = pilot_inputs.load_pilot(verify_images=False)
    path = pilot_inputs.RELEASE / "train_candidates.jsonl"
    pool = [c for c in remaining_inputs._jsonl(path) if c["variant"] == "U"]
    rows = remaining_inputs._ordered(pool, set(), pilot["seed"], variant="U")
    by_id = {row["qid"]: row for row in rows}
    if (
        len(rows) != COUNT
        or len(by_id) != COUNT
        or len({r["seed"] for r in rows}) != COUNT
    ):
        raise ValueError("Unexpected native U count or duplicate question/seed")
    for c in pool:
        if c["qid"] not in by_id:
            continue
        ref = c["reference"]
        if (
            ref["qid"] != c["qid"]
            or ref["answerable"] is not False
            or ref["relation"] != "unanswerable"
            or ref["items"]
            or ref["question"] != c["question"]
            or digest(ref) != c["ref_sha"]
        ):
            raise ValueError(f"Invalid native U reference for {c['qid']}")
    sha = hashlib.sha256()
    with (SOURCE / "annotations/all.jsonl").open("rb") as stream:
        for line in stream:
            sha.update(line)
            raw = json.loads(line)
            if raw["id"] in by_id:
                _check_context(by_id.pop(raw["id"]), raw)
    if sha.hexdigest() != SOURCE_SHA or by_id:
        raise ValueError("Changed or missing native U source annotations")
    return rows, {
        **{
            k: pilot[k]
            for k in (
                "seed",
                "n",
                "dataset_sha",
                "prompt_sha",
                "template_sha",
                "tokenizer_sha",
                "workloads_sha",
            )
        },
        "variant": "U",
        "answerable": False,
        "page_source": "related_context_pages",
        "known_examples_excluded": sum(r["known_example"] for r in pool),
    }


def load(root=ROOT, *, prepare=False, progress=None):
    rows, source = _source()
    return remaining_inputs.load_frozen(
        root, rows, source, NAME, prepare=prepare, progress=progress
    )


if __name__ == "__main__":
    store = load(prepare=True, progress=lambda i, n: print(f"CPU: {i}/{n}"))
    print("Native U questions pending:", len(store.pending()))
