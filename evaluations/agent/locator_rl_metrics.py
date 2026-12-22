"""Pair a finished Locator RL run with the frozen MMlongBench-Doc Agent baseline."""

import ast
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from agent import evidence_coverage
from agent.logging import atomic, read
from agent.loop import FINAL_REASONER_SOURCE
from agent.scoring import metrics
from agent.tools import INITIAL_SEARCH_SOURCE
from evaluations.agent.compare_locator_v2 import verify_cohort
from training.locator_grpo.session import f2


def _policy(trace):
    """Return the actual initial search and last successful Locator submission."""
    initial = None
    pages = set()
    with trace.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] != "tool_result" or not event["outcome"]["ok"]:
                continue
            source, result = event["source"], event["outcome"]["result"]
            if event["name"] == "search" and source == INITIAL_SEARCH_SOURCE:
                initial = {hit["page"] for hit in result}
            elif event["name"] == "call_reasoner" and source != FINAL_REASONER_SOURCE:
                if source not in {"model", "controller_correction"} or not result["_input_pages"]:
                    raise ValueError(f"Invalid policy submission in {trace}")
                pages = set(result["_input_pages"])
    return initial, pages


def _collect(root):
    cases = read(root / "snapshot/inputs/cases.json")
    verify_cohort(cases)
    summary = read(root / "summary.json")
    if not summary["run_finished"] or summary["processed"] != len(cases):
        raise ValueError(f"Unfinished Agent evaluation at {root}")
    rows = read(root / "merged.json")
    acc, f1 = metrics(rows)
    if not math.isclose(acc, summary["accuracy"]) or not math.isclose(f1, summary["f1"]):
        raise ValueError(f"Official metrics disagree with merged.json at {root}")
    coverage = evidence_coverage.analyze(root)
    excluded = set().union(*coverage["excluded_sample_indices"].values())
    results = {row["_sample_index"]: row for row in rows}
    samples = {}
    for case in cases:
        index = case["_sample_index"]
        row = results[index]
        if any(row[key] != case[key] for key in ("question", "answer", "answer_format", "doc_id")):
            raise ValueError(f"Question {index} does not match the frozen cohort")
        # Scoring retries can change latest_trace. Use the original Agent attempt.
        trace = root / "samples" / f"sample_{index:04d}" / Path(row["agent_trace"]).name
        initial, pages = _policy(trace)
        sample = {
            "score": row["score"],
            "submitted": bool(pages),
            "stop": row["stop_reason"],
        }
        samples[index] = sample
        if index in excluded:
            continue
        labels = case["evidence_pages"]
        gold = {i - 1 for i in (ast.literal_eval(labels) if isinstance(labels, str) else labels)}
        sample.update(
            cross_page=len(gold) > 1,
            initial_miss=initial is not None and not gold <= initial,
            policy_full=gold <= pages,
            policy_page_f2=f2(pages, gold),
            memory_page_f2=f2(row.get("evidence_memory", {}).get("pages", ()), gold),
        )

    valid = [s for s in samples.values() if "policy_full" in s]
    cross = [s for s in valid if s["cross_page"]]
    missed = [s for s in valid if s["initial_miss"]]
    tally = {
        "path": str(root),
        "accuracy": acc,
        "f1": f1,
        "total": len(cases),
        "scored": summary["scored"],
        "scoring_errors": summary["scoring_errors"],
        "submitted": sum(s["submitted"] for s in samples.values()),
        "valid": len(valid),
        "cross_page": len(cross),
        "initial_misses": len(missed),
        "policy_full": sum(s["policy_full"] for s in valid),
        "cross_page_full": sum(s["policy_full"] for s in cross),
        "recovered": sum(s["policy_full"] for s in missed),
        "policy_page_f2": mean(s["policy_page_f2"] for s in valid),
        "memory_page_f2": mean(s["memory_page_f2"] for s in valid),
        "requested_all": coverage["overall"]["requested_all"],
    }
    return tally, samples, coverage


# Ratios are in [0, 1] throughout the JSON. Recovery denominators may differ.
_RATES = {
    "accuracy": ("官方 ACC", None),
    "f1": ("官方 F1", None),
    "submitted": ("主动提交成功", "total"),
    "policy_page_f2": ("主动提交 Page F2", None),
    "policy_full": ("主动提交完整证据", "valid"),
    "cross_page_full": ("跨页题主动提交完整证据", "cross_page"),
    "recovered": ("首搜漏页后主动提交完整证据", "initial_misses"),
    "memory_page_f2": ("最终证据记忆 Page F2", None),
    "requested_all": ("曾带齐证据请求 Reasoner（含代交）", "valid"),
}


def _comparison(old, new):
    baseline, before, old_coverage = old
    current, after, coverage = new
    if before.keys() != after.keys() or (
        old_coverage["excluded_sample_indices"] != coverage["excluded_sample_indices"]
    ):
        raise ValueError("Mismatched Agent question or evidence cohorts")
    samples = [
        {
            "sample_index": i,
            "baseline": before[i],
            "locator_rl": after[i],
            "score_delta": after[i]["score"] - before[i]["score"],
        }
        for i in sorted(before)
    ]
    improved = sum(s["score_delta"] > 0 for s in samples)
    declined = sum(s["score_delta"] < 0 for s in samples)
    paired = {
        "improved": improved,
        "declined": declined,
        "unchanged": len(samples) - improved - declined,
    }
    lines = [
        "# MMlongBench-Doc · Locator 对照",
        "",
        (
            f"共 {current['total']} 道可答题，官方逐题得分上升 {improved} 道，"
            f"下降 {declined} 道，持平 {paired['unchanged']} 道。"
        ),
        (
            f"证据指标使用 {current['valid']} 道有效标注题。主动提交取最后一次成功的 Locator 调用，"
            "排除控制器代交，未主动提交时 Page F2 记零。补齐率只统计首搜成功但漏页的题。"
        ),
        "",
        "| 指标 | 原始 Locator | RL Locator | 变化（百分点） |",
        "| --- | ---: | ---: | ---: |",
    ]
    delta = {}
    for key, (name, denominator) in _RATES.items():
        cells, rates = [], []
        for run in (baseline, current):
            n = run[denominator] if denominator else 1
            count = f"{run[key]}/{n} " if denominator else ""
            rates.append(run[key] / n if n else None)
            cells.append(f"{count}{rates[-1]:.3%}" if n else "—")
        change = rates[1] - rates[0] if None not in rates else None
        delta[key] = change
        diff = f"{change * 100:+.3f}" if change is not None else "—"
        lines.append(f"| {name} | {cells[0]} | {cells[1]} | {diff} |")
    data = {
        "baseline": baseline,
        "locator_rl": current,
        "delta": delta,
        "paired": paired,
        "samples": samples,
    }
    return data, "\n".join(lines) + "\n"


def report(run_dir: Path, baseline: Path):
    """Read both runs, writing only to the new run after all checks pass."""
    run_dir, baseline = Path(run_dir).resolve(), Path(baseline).resolve()
    if run_dir == baseline:
        raise ValueError("Do not overwrite the baseline")
    new = _collect(run_dir)
    data, text = _comparison(_collect(baseline), new)
    coverage = new[2]
    atomic(run_dir / "evidence_coverage.json", coverage)
    atomic(run_dir / "comparison.json", data)
    with TemporaryDirectory(dir=run_dir) as temp:
        for name, value in (
            ("evidence_coverage", evidence_coverage.markdown_report(coverage)),
            ("comparison", text),
        ):
            path = Path(temp) / f"{name}.md"
            path.write_text(value, encoding="utf-8")
            path.replace(run_dir / path.name)
    return data
