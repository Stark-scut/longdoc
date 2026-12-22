"""Source-only CPU screening. Never writes policy inputs, samples or OCR data."""

import argparse
import json
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from ..reward_v3.judge import Judge
from ..reward_v3.scoring import digest, reference_completion, reward_sha, score
from .answers import build_reference, parse_list
from .measure import PROMPT, SOURCE, SOURCE_SHA, file_sha
from .population import (
    EMAIL,
    HINT,
    REVIEWED,
    SEED,
    UNSAFE,
    checks,
    document_index,
    norm,
    review_reasons,
    split_for,
)


def code_version():
    root = Path(__file__).resolve().parents[1]
    return {
        str(p.relative_to(root)): file_sha(p)
        for namespace in ["structure", "reward_v3"]
        for p in sorted((root / namespace).glob("*.py"))
    }


def check_reference(ref, judge):
    """Positive and metamorphic tests run before accepting a rule candidate."""

    def run(text):
        return score(text, ref, finish_reason="stop", judge=judge)

    raw = reference_completion(ref)
    result = run(raw)
    if result["reward"] != 1.0 or result["judge_events"]:
        raise ValueError("reference_self_check")
    verdict = "self_only"
    if ref["shape"] == "array":
        example = json.loads(raw)
        values = example["answer"]
        if ref["relation"] == "unordered":
            example["answer"] = list(reversed(values))
            if run(json.dumps(example))["reward"] != 1.0:
                raise ValueError("set_order_sensitive")
            verdict = "set_invariance"
            example["answer"].append(values[0])
            expected = 2 * len(values) / (2 * len(values) + 1)
            if run(json.dumps(example))["reward"] != expected:
                raise ValueError("duplicate_credit")
        else:
            for i, v in enumerate(values[1:], 1):
                if v != values[0]:
                    values[0], values[i] = values[i], values[0]
                    wrong = run(json.dumps(example))
                    if wrong["reward"] is None or wrong["reward"] >= 1:
                        raise ValueError("ambiguous_slot_swap")
                    verdict = "swap_penalty"
                    break
    return verdict, result["ref_sha"]


def _dump(obj, f):
    print(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        file=f,
    )


def _risk_reason(exc):
    message = str(exc)
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", message):
        raise exc
    return message


def screen(source, measure, out):
    release = source / "annotations/all.jsonl"
    metadata = source / "metadata/documents.jsonl"
    m = json.loads((measure / "manifest.json").read_text())
    if (
        m["dataset_sha"] != SOURCE_SHA
        or file_sha(release) != SOURCE_SHA
        or file_sha(measure / "budget.jsonl") != m["budget_sha"]
        or file_sha(PROMPT) != m["prompt_sha"]
        or file_sha(Path(__file__).with_name("measure.py")) != m["code_sha"]
    ):
        raise ValueError("wrong release, budget, measurement code or prompt")
    version = code_version()
    docs, groups, near, risks, viewed, by_doc, freq = document_index(source)
    out.mkdir(parents=True, exist_ok=False)
    counts = defaultdict(Counter)
    unique_docs = defaultdict(set)
    unique_pages = defaultdict(set)
    judge = Judge()  # deliberately offline, even if an environment variable was set
    with ExitStack() as stack:
        files = {
            name: stack.enter_context((out / f"{name}.jsonl").open("x"))
            for name in [
                "candidate",
                "review",
                "exclude",
                "train_candidates",
                "documents",
                "respectively",
                "train_pages",
            ]
        }
        for doc, k in groups.items():
            split = split_for(k)
            _dump(
                {
                    "document_id": doc,
                    "group_id": k,
                    "split": split,
                    "known_example": k in viewed,
                    "risks": sorted(risks[k]),
                },
                files["documents"],
            )
        data = stack.enter_context(release.open())
        budgets = stack.enter_context((measure / "budget.jsonl").open())
        for i, (line, raw) in enumerate(zip(data, budgets, strict=True)):
            r = json.loads(line)
            budget = json.loads(raw)
            qid, doc = r["id"], r["document_id"]
            if (budget["index"], budget["qid"]) != (i, qid):
                raise ValueError("budget misalignment")
            group = groups[doc]
            split = split_for(group)
            q = norm(r["question"])
            pages = (
                r["evidence_pages"] if r["answerable"] else r["related_context_pages"]
            )
            outrow = {
                k: r[k]
                for k in (
                    "index",
                    "shard",
                    "row",
                    "document_id",
                    "kind",
                    "answer_format",
                    "question",
                    "answer",
                    "answerable",
                    "model",
                    "source_domain",
                    "generation_method",
                    "license",
                    "verification_policy",
                )
            }
            outrow.update(
                budget,
                group_id=group,
                split=split,
                pages=sorted(pages),
                variant="T1" if r["answerable"] else "U",
                page_hint=bool(HINT.search(r["question"])),
                template_frequency=freq[q],
                known_example=group in viewed,
            )
            excluded = checks(r, budget, docs[doc], pages)
            reasons = sorted(risks[group])
            if by_doc[(doc, q)] > 1:
                reasons.append("same_doc_duplicate")
            if split == "blind" and group in viewed:
                reasons.append("viewed_blind_group")
            reasons += review_reasons(r, budget, pages)
            respective = r["answer_format"] == "List" and bool(
                re.search(r"\brespectively\b", r["question"], re.IGNORECASE)
            )
            if respective:
                counts["respectively"]["all_raw"] += 1
            if r["answer_format"] == "List":
                try:
                    values = parse_list(r["answer"])
                    counts["list_parse"]["flat"] += 1
                    if any(EMAIL.search(v) or UNSAFE.search(v) for v in values):
                        excluded = excluded or "unsafe_decoded_list"
                    if respective:
                        counts["respectively"]["flat"] += 1
                except ValueError as e:
                    cause = _risk_reason(e)
                    counts["list_parse"][cause] += 1
                    if cause == "list_unsafe_text":
                        excluded = excluded or cause
                    else:
                        reasons.append(cause)
            if not excluded and not reasons:
                audit = {}
                try:
                    ref = build_reference(r, audit=audit)
                    test, ref_sha = check_reference(ref, judge)
                except ValueError as e:
                    reasons.append(_risk_reason(e))
                else:
                    outrow.update(
                        reference=ref, ref_sha=ref_sha, verification=test, rule=audit
                    )
                    counts["verification"][test] += 1
                    for key in (
                        "kind",
                        "answer_format",
                        "model",
                        "source_domain",
                        "verification_policy",
                    ):
                        counts["candidate_" + key][r[key]] += 1
                    counts["candidate_relation"][ref["relation"]] += 1
                    counts["candidate_page_count"][len(pages)] += 1
                    counts["candidate_page_hint"][str(outrow["page_hint"])] += 1
                    counts["candidate_atoms"].update(audit["types"])
                    counts["candidate_splits"][split] += 1
                    for key in ("candidate", split):
                        unique_docs[key].add(doc)
                        unique_pages[key].update((doc, p) for p in pages)
                    if split == "train":
                        counts["train_kind"][r["kind"]] += 1
                        counts["train_relation"][ref["relation"]] += 1
                        counts["train_cross_page"]["answerable"] += bool(
                            r["answerable"] and len(pages) > 1
                        )
            if excluded:
                reasons.insert(0, excluded)
            status = "exclude" if excluded else "review" if reasons else "candidate"
            outrow["status"] = status
            outrow["reasons"] = list(dict.fromkeys(reasons))
            counts["status"][status] += 1
            counts["source_kind"][r["kind"]] += 1
            if reasons:
                counts[status + "_primary"][reasons[0]] += 1
                counts[status + "_all"].update(outrow["reasons"])
            _dump(outrow, files[status])
            if status == "candidate" and split == "train":
                _dump(outrow, files["train_candidates"])
            if respective:
                counts["respectively"][status] += 1
                _dump(
                    {
                        "qid": qid,
                        "index": i,
                        "status": status,
                        "reasons": outrow["reasons"],
                        "test": outrow.get("verification"),
                        "relation": outrow.get("reference", {}).get("relation"),
                    },
                    files["respectively"],
                )
            if (i + 1) % 10000 == 0:
                print(i + 1, dict(counts["status"]), flush=True)
        for doc, p in sorted(unique_pages["train"]):
            _dump(
                {"document_id": doc, "page_index": p, "image": docs[doc]["images"][p]},
                files["train_pages"],
            )
    if sum(counts["status"].values()) != m["rows"] or code_version() != version:
        raise RuntimeError("incomplete run or code changed during screening")
    result = {
        "stage": "rules_only_no_ocr_no_rollout",
        "dataset_sha": SOURCE_SHA,
        "metadata_sha": file_sha(metadata),
        "measure": m,
        "code": version,
        "seed": SEED,
        "known_example_indices": sorted(REVIEWED),
        "candidate_documents": {k: len(v) for k, v in unique_docs.items()},
        "unique_pages": {k: len(v) for k, v in unique_pages.items()},
        "near_title_pairs": near,
        "document_groups": len(set(groups.values())),
        "reward_sha": reward_sha(judge),
        "screen_sha": digest([version, SEED, m]),
        "counts": counts,
        "files": {p.name: file_sha(p) for p in sorted(out.glob("*.jsonl"))},
    }
    (out / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(dict(counts["status"]), dict(counts["candidate_splits"]), flush=True)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=SOURCE)
    cli.add_argument("--measure", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    screen(args.source, args.measure, args.out)
