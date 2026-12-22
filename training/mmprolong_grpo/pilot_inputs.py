"""Validate the frozen pure-image pilot without loading a model or contacting a service."""

import hashlib
import json

from .reward_v3.scoring import digest
from .structure.measure import MODEL, PROMPT, REPO, SOURCE_SHA, file_sha
from .throughput import inputs

FOLDER = REPO / "output/mmprolong_grpo/throughput_image_v1/inputs"
RELEASE = inputs.RELEASE
_FIELDS = (
    "question",
    "document_id",
    "group_id",
    "pages",
    "kind",
    "raw_tokens",
    "page_hint",
    "ref_sha",
)


def _validate_groups(rows, work):
    shards = work["shards"]
    if len(shards) != 2 or any(
        len(s["bench"]) != work["per_gpu"] or len(s["warmup"]) != 2 for s in shards
    ):
        raise ValueError("incomplete timing fixtures")
    selected = rows + [r for s in shards for r in s["warmup"] + s["bench"]]
    for key in ("qid", "document_id", "group_id", "seed"):
        if len({r[key] for r in selected}) != len(selected):
            raise ValueError(f"duplicated pilot or timing {key}")
    for row in selected:
        seed = row["seed"]
        expected = (
            int.from_bytes(inputs._hash(work["seed"], "draw|" + row["qid"])[:7], "big")
            * inputs.N
        )
        if type(seed) is not int or seed != expected:
            raise ValueError(f"invalid draw seeds for {row['qid']}")


def _check_candidates(rows, candidates):
    pending = {r["qid"]: r for r in rows}
    seen = set()
    for c in candidates:
        qid = c["qid"]
        if qid not in pending:
            continue
        row = pending[qid]
        ref = c["reference"]
        if (
            qid in seen
            or c["status"] != "candidate"
            or c["split"] != "train"
            or c["known_example"] is not False
            or c["variant"] != "T1"
            or c["answerable"] is not True
            or any(row[k] != c[k] for k in _FIELDS)
            or ref["qid"] != qid
            or ref["answerable"] is not True
            or ref["question"] != row["question"]
            or digest(ref) != row["ref_sha"]
        ):
            raise ValueError(f"pilot release mismatch for {qid}")
        seen.add(qid)
    if len(seen) != len(rows):
        raise ValueError("missing pilot reference")


def load_pilot(*, verify_images: bool = True) -> tuple[list[dict], dict]:
    """Return original pilot rows in file order and a compact run identity."""
    path = FOLDER / "pilot1000.jsonl"
    workload = FOLDER / "workloads.json"
    work = json.loads(workload.read_text())
    release = json.loads((RELEASE / "summary.json").read_text())
    manifest = {
        "dataset_sha": SOURCE_SHA,
        "pilot_sha": file_sha(path),
        "prompt_sha": hashlib.sha256(inputs.image_prompt().encode()).hexdigest(),
        "template_sha": file_sha(MODEL / "chat_template.jinja"),
        "tokenizer_sha": file_sha(MODEL / "tokenizer.json"),
        "n": inputs.N,
    }
    if (
        any(work[k] != v for k, v in manifest.items())
        or work["system_prompt"] != inputs.image_prompt()
        or release["dataset_sha"] != SOURCE_SHA
        or release["measure"]["prompt_sha"] != file_sha(PROMPT)
        or any(
            release["measure"][k] != manifest[k]
            for k in ("template_sha", "tokenizer_sha")
        )
    ):
        raise ValueError("pilot, release or processor identity changed")
    for name in ("train_candidates.jsonl", "train_pages.jsonl"):
        sha = file_sha(RELEASE / name)
        if sha != work["files"][name] or sha != release["files"][name]:
            raise ValueError(f"source changed: {name}")
    with path.open() as f:
        rows = list(map(json.loads, f))
    if len(rows) != 1000 or inputs._stats(rows) != work["pilot"]:
        raise ValueError("pilot size or composition changed")
    _validate_groups(rows, work)
    with (RELEASE / "train_candidates.jsonl").open() as f:
        _check_candidates(rows, map(json.loads, f))
    with (RELEASE / "train_pages.jsonl").open() as f:
        images = {
            (r["document_id"], r["page_index"]): r["image"] for r in map(json.loads, f)
        }
    for r in rows:
        names = inputs._images(r)
        if (
            not 0 < r["prompt_tokens"] <= 8192 - 1024
            or len(r["image_sha256"]) != len(names)
            or names != [images.get((r["document_id"], p)) for p in r["pages"]]
        ):
            raise ValueError(f"invalid pilot pages or budget for {r['qid']}")
        if verify_images:
            # request() checks the original WebP bytes against each page SHA.
            inputs.request(r, "cpu_check")
    return rows, {**manifest, "workloads_sha": file_sha(workload), "seed": work["seed"]}
