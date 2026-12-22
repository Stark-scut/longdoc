"""Freeze the remaining answerable T1 questions after the two pilots and timing runs."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from . import batch_inputs, rollout
from .batch_pages import enrich
from .pilot_inputs import _FIELDS, RELEASE, _check_candidates
from .pilot_store import Store, identity
from .structure.measure import file_sha
from .throughput import inputs
from .throughput.bench import validate

ROOT = batch_inputs.BASE / "remaining_image_v1"
COUNT = 28269
CARDS = 6
NAME = "remaining.jsonl"
TIMING = (
    ("throughput_image_v1", "run_20261221_204627_571064", "c96"),
    ("throughput_queue_v1", "run_20261221_212630_677096", "c128"),
)


def _jsonl(path):
    with path.open() as f:
        yield from map(json.loads, f)


def _timed():
    known = {}
    for directory, run, stage in TIMING:
        home = batch_inputs.BASE / directory
        folder = home / run
        config = json.loads((folder / "run.json").read_text())
        path = home / "inputs/workloads.json"
        if (folder / "DONE").read_text().strip() != "OK" or file_sha(path) != config[
            "workloads_sha"
        ]:
            raise ValueError(f"Unverified timing run {run}")
        work = json.loads(path.read_text())
        for part, field in [("warmup", "warmup"), (stage, "bench")]:
            expected = {r["qid"]: r for s in work["shards"] for r in s[field]}
            for rec in _jsonl(folder / f"{part}.jsonl"):
                validate(rec["response"], config["alias"])
                item = expected.pop(rec["qid"])
                if rec["seed"] != item["seed"] or rec["pages"] != item["pages"]:
                    raise ValueError("Timing draw mismatch")
                if known.setdefault(item["qid"], item) != item:
                    raise ValueError("Inconsistent timing question")
            if expected:
                raise ValueError(f"Incomplete timing draws in {part}")
    return known


def _ordered(pool, excluded, seed, *, variant="T1"):
    """Distribute near-equal token budgets in shuffled, six-question blocks."""
    if variant not in ("T1", "U"):
        raise ValueError("Unsupported image rollout variant")
    answerable = variant == "T1"
    rows = []
    for c in pool:
        if (
            c["qid"] in excluded
            or c["status"] != "candidate"
            or c["split"] != "train"
            or c["known_example"] is not False
            or c["variant"] != variant
            or c["answerable"] is not answerable
        ):
            continue
        r = {k: c[k] for k in ("qid", *_FIELDS)}
        if variant == "U":
            r.update(variant=variant, answerable=answerable)
        r["seed"] = (
            int.from_bytes(inputs._hash(seed, "draw|" + r["qid"])[:7], "big") * inputs.N
        )
        rows.append(r)
    rows.sort(key=lambda r: (r["kind"], len(r["pages"]), r["raw_tokens"], r["qid"]))
    blocks = []
    for i in range(0, len(rows), CARDS):
        group = rows[i : i + CARDS]
        group.sort(key=lambda r: inputs._hash(seed, "lane|" + r["qid"]))
        # Leave the only potentially short block last to preserve the modulo split.
        blocks.append(
            (len(group) != CARDS, inputs._hash(seed, f"order_remaining|{i}"), group)
        )
    return [row for _, _, group in sorted(blocks) for row in group]


def _source():
    former = {}
    checksums = {}
    for n, root in [(1000, rollout.ROOT), (4000, batch_inputs.ROOT)]:
        old = rollout._load(root, verify_images=False, batch=n)
        if not old.done.is_file() or old.pending():
            raise ValueError(f"Missing completed pilot {n}")
        checksums[str(n)] = json.loads(old.done.read_text())["rollouts_sha"]
        former.update({r["qid"]: r for r in old.rows})
    timing = _timed()
    if len(former) != 5000 or len(timing) != 262 or former.keys() & timing.keys():
        raise ValueError("Unexpected historical question identities")
    prior = {**former, **timing}
    work = json.loads((rollout.FOLDER / "workloads.json").read_text())
    source = RELEASE / "train_candidates.jsonl"
    rows = _ordered(_jsonl(source), prior, work["seed"])
    if len(rows) != COUNT:
        raise ValueError(f"Candidate pool changed: {len(rows)} questions")
    combined = rows + list(prior.values())
    for key in ("qid", "seed"):
        if len({r[key] for r in combined}) != len(combined):
            raise ValueError(f"Duplicate {key}")
    _check_candidates(combined, _jsonl(source))
    groups = {x["group_id"] for x in prior.values()}
    return rows, {
        **{
            k: work[k]
            for k in (
                "seed",
                "n",
                "dataset_sha",
                "prompt_sha",
                "template_sha",
                "tokenizer_sha",
                "files",
            )
        },
        "prior_exports": checksums,
        "timing_runs": list(map(list, TIMING)),
        "omitted_pilot_questions": len(former),
        "omitted_timing_questions": len(timing),
        "shared_group_questions": sum(r["group_id"] in groups for r in rows),
        "excluded_by": "qid",
    }


def _summary(rows, source, path):
    return {
        **source,
        "pilot_sha": file_sha(path),
        "stats": inputs._stats(rows),
        "documents": len({r["document_id"] for r in rows}),
        "groups": len({r["group_id"] for r in rows}),
        "unique_pages": len({(r["document_id"], p) for r in rows for p in r["pages"]}),
        "replicas": [inputs._stats(rows[i::CARDS]) for i in range(CARDS)],
    }


def _prepare(rows, source, folder, progress, name):
    folder.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"Freezing {len(rows)} questions and checking WebP headers, hashes and token budgets.",
        flush=True,
    )
    enrich(rows, decode=False, progress=progress)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp)
        path = stage / name
        with path.open("x") as f:
            for r in rows:
                print(json.dumps(r, ensure_ascii=False, separators=(",", ":")), file=f)
        meta = _summary(rows, source, path)
        (stage / "summary.json").write_text(json.dumps(meta, indent=2) + "\n")
        stage.rename(folder)


def load(root=ROOT, *, prepare=False, progress=None):
    expected, source = _source()
    return load_frozen(root, expected, source, NAME, prepare=prepare, progress=progress)


def load_frozen(root, expected, source, name, *, prepare=False, progress=None):
    folder = root / "inputs"
    if prepare and not folder.exists():
        _prepare([r.copy() for r in expected], source, folder, progress, name)
    path = folder / name
    rows = list(_jsonl(path))
    for want, r in zip(expected, rows, strict=True):
        if (
            {k: v for k, v in r.items() if k not in batch_inputs.EXTRA} != want
            or not 0 < r["prompt_tokens"] <= 8192 - 1024
            or len(r["image_sha256"]) != len(r["pages"])
        ):
            raise ValueError(f"Invalid frozen input for {want['qid']}")
    meta = _summary(rows, source, path)
    if meta != json.loads((folder / "summary.json").read_text()):
        raise ValueError("Changed source or frozen inputs")
    return Store(root, rows, identity(rows, meta))


if __name__ == "__main__":

    def show(done, total):
        print(f"CPU: {done}/{total} questions", flush=True)

    store = load(prepare=True, progress=show)
    print(
        f"Pending {len(store.pending())} questions, {Counter(r['kind'] for r in store.rows)}"
    )
