"""Build a separate recovery queue for distributed questions. No label rewriting."""

import argparse
import json
from collections import Counter
from pathlib import Path

from ..structure.answers import parse_list
from ..structure.measure import file_sha
from .verify import rows


def lane(row):
    if (
        row["status"] != "review"
        or row["split"] != "train"
        or not row["answerable"]
        or row["kind"] != "multi_distributed"
        or not 2 <= len(row["pages"]) <= 4
        or row["answer_tokens"] > 96
        or row["page_error"]
        or row["thumb_tokens"] > 8192
        or set(row["reasons"])
        & {
            "near_title",
            "retracted",
            "arithmetic_shortcut",
            "same_doc_duplicate",
            "document_wide",
        }
    ):
        return None
    if row["answer_format"] == "List":
        try:
            values = parse_list(row["answer"])
        except ValueError:
            return None
        if 2 <= len(values) <= 8:
            return "flat_list"
    if row["answer_format"] == "String":
        return "short_string"
    return None


def build(root, out):
    summary = json.loads((root / "summary.json").read_text())
    src = root / "review.jsonl"
    if summary["files"][src.name] != file_sha(src):
        raise ValueError("review file changed")
    grouped = {"flat_list": [], "short_string": []}
    for r in rows(src):
        key = lane(r)
        if key:
            grouped[key].append(r)
    out.mkdir(parents=True, exist_ok=False)
    counts = {}
    for key, subset in grouped.items():
        # Shorter references and questions without page hints first. Interleave documents.
        subset.sort(
            key=lambda r: (
                r["page_hint"],
                r["answer_tokens"],
                len(r["pages"]),
                r["qid"],
            )
        )
        visits = Counter()
        for row in subset:
            doc = row["document_id"]
            row["document_round"] = visits[doc]
            visits[doc] += 1
        subset.sort(key=lambda r: r["document_round"])
        path = out / (key + ".jsonl")
        with path.open("x") as f:
            for row in subset:
                print(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=f
                )
        counts[key] = {
            "rows": len(subset),
            "documents": len(visits),
            "sha256": file_sha(path),
        }
    print(counts)
    (out / "summary.json").write_text(
        json.dumps(
            {
                "status": "review_only",
                "source_sha": summary["files"][src.name],
                "queues": counts,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.root, args.out)
