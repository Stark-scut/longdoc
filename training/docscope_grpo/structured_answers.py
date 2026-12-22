"""Rebuild lossless, typed DocScope references. No model or network required."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

from agent.logging import atomic, read, sha
from training.reasoner_rl.docscope import D, R, jsonl

from . import docscope_labels as labels
from .quantity_reward import targets
from .reward import number

SCHEMA = "docscope-structured-v2"
OUT = R / "output/docscope_grpo_962"
RAW = D / "benchmark.json"
AUDIT = R / "output/analysis/docscope_answer_types/all_formats_8192.csv"
QUANTITY_GROUPS = {
    "整数",
    "小数",
    "金额与货币单位",
    "带单位或量级的数量",
    "百分数",
    "其他数值写法",
}


def quantity(value, question, index):
    parsed = targets(value)
    first = parsed[0]
    bare = first.unit == "percent" and (
        re.search(r"\b(?:percent(?:age)?s?|pct)\b|%", question, re.IGNORECASE)
        is not None
        or index in {282, 382, 384, 439, 442, 457, 461, 541}
    )
    return {
        "unit": first.unit,
        "factor": str(first.factor),
        "base_value": str(first.value),
        "allow_bare_percent": bare,
    }


def reference(i, row):
    question, raw = row["question"], row["answer"]
    value = raw.strip()
    aliases = list(labels.ALIASES.get(i, ()))
    answerable = row["answerable"] == "True"
    extra = {}
    if not answerable:
        kind, value = "unanswerable", None
    elif i in labels.SETS or i in labels.ORDERED:
        kind = "unordered" if i in labels.SETS else "ordered"
        value = (labels.SETS if i in labels.SETS else labels.ORDERED)[i].split("|")
        extra["item_aliases"] = labels.ITEM_ALIASES.get(i, [[] for _ in value])
        extra["literal_items"] = i in {
            121,
            170,
            173,
            405,
            406,
            537,
            608,
            610,
            632,
            739,
            1032,
            1034,
            1040,
            1077,
        }
        if (
            len(set(value)) != len(value)
            or len(value) < 2
            or len(extra["item_aliases"]) != len(value)
        ):
            raise ValueError(i)
    elif i in labels.FIELDS:
        kind, value = "fields", []
        extra.update(roles=[], field_rules=[], require_roles=i in labels.REQUIRE_ROLES)
        for pos, (role, field) in enumerate(labels.FIELDS[i]):
            extra["roles"].append(role)
            value.append(field)
            try:
                rule = quantity(field, question, i)
            except ValueError:
                rule = None
            extra["field_rules"].append(
                None if (i, pos) in labels.LITERAL_FIELDS else rule
            )
    elif i in labels.RANGES or i in labels.UNIT_LITERALS:
        kind = "range" if i in labels.RANGES else "unit_literal"
        extra["unit"], value, *variants = (
            labels.RANGES if kind == "range" else labels.UNIT_LITERALS
        )[i]
        aliases.extend(variants)
    elif i in labels.DATES or i in labels.YEARS:
        kind = "date"
        value, *variants = labels.DATES.get(i, [value])
        aliases.extend(variants)
    elif i in labels.IDENTIFIERS:
        kind = "identifier"
        value = labels.TEXT.get(i, value)
    elif i == 803:
        kind = "boolean"
    elif i in labels.QUANTITIES or row["inferred"] in QUANTITY_GROUPS:
        kind = "quantity"
        value = labels.QUANTITIES.get(i, value)
        extra.update(quantity(value, question, i))
        if (
            i not in {459, 941}
            and value != raw.strip()
            and number(raw)
            and not number(raw)[1]
        ):
            extra["in_question_units"] = raw.strip()
    elif row["inferred"] == "其他文本、标识或说明" or i in {1, 403}:
        kind = "text"
        value = labels.TEXT.get(i, value)
    else:
        raise ValueError(f"Unreviewed answer type at index {i}")
    # Retain literal source forms, except when wrong or missing required fields.
    if (
        answerable
        and raw.strip() != value
        and i not in {429, 459, 107, 217, 220, 838}
        and (kind != "quantity" or i != 941)
    ):
        aliases.append(raw.strip())
    return dict(
        schema=SCHEMA,
        qid=row["id"],
        index=i,
        question=question,
        is_answerable=answerable,
        kind=kind,
        gold=value,
        aliases=list(dict.fromkeys(aliases)),
        **extra,
    )


def annotate():
    if sha(RAW) != labels.SOURCE_SHA or sha(AUDIT) != labels.AUDIT_SHA:
        raise ValueError(
            "DocScope release or size audit changed. Recheck the indexed annotations first."
        )
    originals = read(RAW)
    with AUDIT.open(encoding="utf-8-sig", newline="") as stream:
        audit = list(csv.DictReader(stream))
    result = []
    for i, (q, row) in enumerate(zip(originals, audit, strict=True)):
        truth = q["answer"]
        pages = sorted({e["page"] - 1 for e in q["evidences"]})
        if not (
            i == int(row["index"])
            and row["id"] == q["id"]
            and row["question"] == q["question"]
            and row["doc"] == q["pdf"]["doc_id_str"]
            and row["split"] == q["split"]
            and row["answer"] == truth["answer_text"]
            and str(truth["is_answerable"]) == row["answerable"]
            and len(pages) == int(row["pages"])
            and bool(row["answer"].strip()) == truth["is_answerable"]
        ):
            raise ValueError(f"Reference mismatch at {i}")
        ref = reference(i, row)
        excluded = row["exclusion"]
        extra_page = int(row["extra_page"]) if row["extra_page"] else None
        if not excluded:
            if not pages or int(row["images"]) > 12 or int(row["tokens"]) > 8192:
                raise ValueError(i)
            if not truth["is_answerable"]:
                ids = {e["local_id"] for e in q["evidences"]}
                if not q["facts"] or not all(
                    f["evidence_local_id"] in ids for f in q["facts"]
                ):
                    raise ValueError(f"Unlinked native unanswerable at {i}")
            if extra_page is not None and (
                extra_page in pages
                or not truth["is_answerable"]
                or int(row["t2_tokens"]) > 8192
            ):
                raise ValueError(f"Invalid distractor at {i}")
        result.append(
            dict(
                **ref,
                raw_answer=row["answer"],
                source_type=row["inferred"],
                split=row["split"],
                doc_id=row["doc"],
                pages=pages,
                extra_page=extra_page,
                images=int(row["images"] or 0),
                tokens=int(row["tokens"] or 0),
                t2_tokens=int(row["t2_tokens"] or 0),
                excluded=excluded,
                old598=row["trained598"] == "True",
                note=labels.NOTES.get(i, ""),
                provenance=(
                    "native_insufficient"
                    if not truth["is_answerable"]
                    else "reviewed_overlay"
                    if i in labels.NOTES
                    or i in labels.QUANTITIES
                    or ref["kind"] not in ("quantity", "text")
                    else "source_scalar"
                ),
            )
        )
    usable = [r for r in result if not r["excluded"]]
    if len({r["qid"] for r in result}) != 1124 or len(usable) != 962:
        raise ValueError("Unexpected dataset size")
    return result


AUDIT_FIELDS = {
    "raw_answer",
    "source_type",
    "split",
    "doc_id",
    "pages",
    "extra_page",
    "images",
    "tokens",
    "t2_tokens",
    "excluded",
    "old598",
    "note",
    "provenance",
}


def solution(row):
    return {k: v for k, v in row.items() if k not in AUDIT_FIELDS}


def main():
    rows = annotate()
    OUT.mkdir(exist_ok=True, parents=True)
    jsonl(OUT / "annotations.jsonl", rows)
    keys = [
        "index",
        "qid",
        "split",
        "excluded",
        "old598",
        "source_type",
        "kind",
        "question",
        "raw_answer",
        "gold",
        "unit",
        "roles",
        "aliases",
        "note",
        "provenance",
    ]
    with (OUT / "review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(row[k], ensure_ascii=False)
                    if isinstance(row.get(k), list)
                    else row.get(k, "")
                    for k in keys
                }
            )
    report = {
        "schema": SCHEMA,
        "raw_sha": sha(RAW),
        "audit_sha": sha(AUDIT),
        "overlay_sha": sha(labels.__file__),
        "code_sha": sha(Path(__file__)),
        "annotations_sha": sha(OUT / "annotations.jsonl"),
        "pages_zero_based": True,
        "source_label_only_for_insufficient": True,
    }
    for name, group in (
        ("all", rows),
        ("eligible", [r for r in rows if not r["excluded"]]),
    ):
        report[name] = {
            "questions": len(group),
            "docs": len({r["doc_id"] for r in group}),
            "kinds": Counter(r["kind"] for r in group),
            "splits": Counter(r["split"] for r in group),
            "multi_candidate_review": Counter(
                r["kind"] for r in group if r["source_type"] == "多项或列表"
            ),
        }
    atomic(OUT / "annotation_manifest.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
