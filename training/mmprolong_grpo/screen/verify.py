"""Reconcile frozen release, reference hashes, document groups and training views."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from ..reward_v3.judge import Judge
from ..reward_v3.scoring import digest, reward_sha
from ..structure.measure import SOURCE, SOURCE_SHA, file_sha
from ..structure.population import split_for
from ..structure.prescreen import code_version


def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def verify(source, root):
    meta = json.loads((root / "summary.json").read_text())
    raw = source / "annotations/all.jsonl"
    if not (
        meta["dataset_sha"] == SOURCE_SHA == file_sha(raw)
        and meta["metadata_sha"] == file_sha(source / "metadata/documents.jsonl")
        and meta["code"] == code_version()
        and meta["reward_sha"] == reward_sha(Judge())
    ):
        raise ValueError("data, code or reward version mismatch")
    for name, sha in meta["files"].items():
        if file_sha(root / name) != sha:
            raise ValueError(f"corrupt output {name}")
    docs = {r["document_id"]: r for r in rows(root / "documents.jsonl")}
    seen = {}
    groups = defaultdict(set)
    views = {}
    pages = set()
    statuses = Counter()
    split_count = Counter()
    for status in ("candidate", "review", "exclude"):
        for r in rows(root / (status + ".jsonl")):
            doc = docs[r["document_id"]]
            split = split_for(doc["group_id"])
            if (
                r["split"] != split
                or doc["split"] != split
                or doc["group_id"] != r["group_id"]
                or r["status"] != status
                or r["qid"] in seen
            ):
                raise ValueError("duplicate or conflicting assignment")
            groups[doc["group_id"]].add(split)
            seen[r["qid"]] = (r["index"], r["document_id"], r["pages"])
            statuses[status] += 1
            if status != "candidate":
                if not r["reasons"]:
                    raise ValueError("unexplained exclusion")
                continue
            ref = r["reference"]
            if (
                r["ref_sha"] != digest(ref)
                or ref["qid"] != r["qid"]
                or ref["question"] != r["question"]
                or r["reasons"]
                or doc["risks"]
                or (split == "blind" and doc["known_example"])
                or not 1 <= len(r["pages"]) <= 4
                or r["thumb_tokens"] > 8192
                or r["page_error"]
            ):
                raise ValueError("invalid candidate")
            split_count[split] += 1
            if split == "train":
                views[r["qid"]] = digest(r)
                pages.update((r["document_id"], p) for p in r["pages"])
    if any(len(s) != 1 for s in groups.values()):
        raise ValueError("group leakage")
    for i, row in enumerate(rows(raw)):
        selected = sorted(
            row["evidence_pages"] if row["answerable"] else row["related_context_pages"]
        )
        if seen.pop(row["id"]) != (i, row["document_id"], selected):
            raise ValueError("source mismatch")
    for r in rows(root / "train_candidates.jsonl"):
        if views.pop(r["qid"]) != digest(r):
            raise ValueError("training row mismatch")
    for r in rows(root / "train_pages.jsonl"):
        pages.remove((r["document_id"], r["page_index"]))
    if (
        seen
        or views
        or pages
        or statuses != meta["counts"]["status"]
        or split_count != meta["counts"]["candidate_splits"]
    ):
        raise ValueError("incomplete output")
    print(
        "Verified",
        dict(statuses),
        dict(split_count),
        len(groups),
        "disjoint document groups",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    verify(args.source, args.out)
