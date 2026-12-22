"""Freeze the independent 4,000-question continuation of the image-only T1 pilot."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .pilot_inputs import (
    _FIELDS,
    FOLDER,
    RELEASE,
    _check_candidates,
    _validate_groups,
    load_pilot,
)
from .structure.measure import REPO, file_sha
from .throughput import inputs

BASE = REPO / "output/mmprolong_grpo"
ROOT = BASE / "pilot4000_image_v1"
BATCH = ROOT / "inputs"
NAME = "pilot4000.jsonl"
# Rarer strata get first choice when multiple questions share a document.
QUOTAS = {
    "multi_distributed": 80,
    "multi_local": 420,
    "reasoning_multi": 1500,
    "reasoning": 1200,
    "single": 800,
}
EXTRA = ("image_sha256", "input_bytes", "prompt_tokens")


def _layer(r):
    if r["kind"] == "reasoning" and len(r["pages"]) > 1:
        return "reasoning_multi"
    return r["kind"]


def _select(candidates, previous, seed, quotas=QUOTAS):
    seen = {k: {r[k] for r in previous} for k in ("group_id", "document_id", "qid")}
    pools = defaultdict(list)
    for r in candidates:
        if (
            r["status"] == "candidate"
            and r["split"] == "train"
            and r["known_example"] is False
            and r["variant"] == "T1"
            and r["answerable"] is True
            and _layer(r) in quotas
        ):
            pools[_layer(r)].append(r)
    pairs = []
    for layer, count in quotas.items():
        selected = []
        for r in sorted(
            pools[layer], key=lambda x: hashlib.sha256(x["qid"].encode()).digest()
        ):
            if any(r[k] in ids for k, ids in seen.items()):
                continue
            for k, ids in seen.items():
                ids.add(r[k])
            item = {k: r[k] for k in ("qid", *_FIELDS)}
            item["seed"] = (
                int.from_bytes(inputs._hash(seed, "draw|" + r["qid"])[:7], "big")
                * inputs.N
            )
            selected.append(item)
            if len(selected) == count:
                break
        if len(selected) != count or count % 2:
            raise ValueError(f"Unable to balance {layer}: {len(selected)}/{count}")
        # The dispatcher assigns even/odd positions to distinct replicas.
        selected.sort(key=lambda r: (len(r["pages"]), r["raw_tokens"], r["qid"]))
        for a, b in zip(selected[::2], selected[1::2], strict=True):
            key = inputs._hash(seed, "batch4000|" + a["qid"])
            pairs.append((key, (a, b) if key[0] % 2 else (b, a)))
    return [r for _, pair in sorted(pairs, key=lambda p: p[0]) for r in pair]


def _source():
    pilot, meta = load_pilot(verify_images=False)
    previous = list(pilot)
    workloads = []
    for folder, n in ((FOLDER, 48), (BASE / "throughput_queue_v1/inputs", 128)):
        path = folder / "workloads.json"
        work = json.loads(path.read_text())
        if work["per_gpu"] != n or any(
            work[k] != meta[k]
            for k in (
                "pilot_sha",
                "dataset_sha",
                "seed",
                "n",
                "prompt_sha",
                "template_sha",
                "tokenizer_sha",
            )
        ):
            raise ValueError("Benchmark inputs do not match the original pilot")
        _validate_groups(pilot, work)
        previous.extend(r for s in work["shards"] for r in s["bench"] + s["warmup"])
        workloads.append(file_sha(path))
    used_groups = len({r["group_id"] for r in previous})
    if used_groups != 1260:
        raise ValueError(
            f"Unexpected pilot and benchmark overlap: {used_groups} groups"
        )
    with (RELEASE / "train_candidates.jsonl").open() as f:
        rows = _select(map(json.loads, f), previous, meta["seed"])
    with (RELEASE / "train_candidates.jsonl").open() as f:
        _check_candidates(rows, map(json.loads, f))
    seeds = {r["seed"] for r in rows}
    if len(seeds) != len(rows) or not seeds.isdisjoint(r["seed"] for r in previous):
        raise ValueError("Repeated draw seed block")
    if sum(len(r["pages"]) > 1 for r in rows) != 2000:
        raise ValueError("Unexpected page mix")
    return rows, {
        **meta,
        "original_pilot_sha": meta["pilot_sha"],
        "benchmark_shas": workloads,
        "excluded_groups": used_groups,
        "quotas": QUOTAS,
    }


def _manifest(rows, source, path):
    return {
        **source,
        "pilot_sha": file_sha(path),
        "stats": inputs._stats(rows),
        "replicas": [
            {
                **inputs._stats(rows[k::2]),
                "layers": dict(Counter(map(_layer, rows[k::2]))),
            }
            for k in (0, 1)
        ],
    }


def prepare():
    from .batch_pages import enrich

    if BATCH.exists():
        raise FileExistsError(f"Frozen inputs already available: {BATCH}")
    rows, source = _source()
    print(
        f"Selected {len(rows)} new questions. Checking {sum(len(r['pages']) for r in rows)} WebP pages.",
        flush=True,
    )
    enrich(rows)
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp)
        path = folder / NAME
        with path.open("x") as f:
            for r in rows:
                print(json.dumps(r, ensure_ascii=False, separators=(",", ":")), file=f)
        manifest = _manifest(rows, source, path)
        (folder / "summary.json").write_text(json.dumps(manifest, indent=2) + "\n")
        folder.rename(BATCH)
    print(BATCH, manifest["pilot_sha"], manifest["stats"])


def load_batch(*, verify_images=True):
    expected, source = _source()
    path = BATCH / NAME
    with path.open() as f:
        rows = list(map(json.loads, f))
    for r, want in zip(rows, expected, strict=True):
        if (
            {k: v for k, v in r.items() if k not in EXTRA} != want
            or not 0 < r["prompt_tokens"] <= 8192 - 1024
            or len(r["image_sha256"]) != len(r["pages"])
        ):
            raise ValueError(f"Input mismatch at {want['qid']}")
    manifest = _manifest(rows, source, path)
    if manifest != json.loads((BATCH / "summary.json").read_text()):
        raise ValueError("Changed batch inputs or source manifest")
    if verify_images:
        for r in rows:
            inputs.request(r, "cpu_check")
    return rows, manifest


if __name__ == "__main__":
    prepare()
