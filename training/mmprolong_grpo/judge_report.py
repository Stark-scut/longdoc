"""Replay cached v3 verdicts under strict and terminal-JSON screening rules."""

import json
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path

from .judge_workload import score_both
from .screen.groups import EPS, classify

MODES = ("strict", "content")
_KIND = re.compile(r"(?:^|_)(single|reasoning|multi_local|multi_distributed)_\d+$")


def _emit(stream, row):
    print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)


def _counts(group, scores):
    reason = group["reason"]
    return {
        "groups": 1,
        "draws": len(scores),
        "unscored": len(group["unscored"]),
        "missing": len(group["missing"]),
        "extracted": sum(s["tail_extracted"] for s in scores),
        "pending": int(reason == "pending"),
        "kept": int(group["keep"]),
        "low_support_kept": int(group["keep"] and group.get("low_support", False)),
        "reward_diff": int(reason != "pending" and group["reward"]["spread"] > EPS),
        "all8": int(group.get("full") == 8),
        "all_zero": int(group.get("zero") == 8),
        "format_only": int(reason == "format_only"),
    }


def _markdown(summary):
    lines = [
        "# MMProLong 纯图像预筛",
        "",
        "两套口径使用同一批生成结果，题数不可相加。严格口径使用完整回答。内容口径会在格式错误时提取唯一合规的末尾 JSON，截断回答保留原判。",
        "",
        "|口径|题型|题数|有奖励差异|有内容差异|仅格式或截断差异|8 次满分|8 次内容零分|待判|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, label in zip(MODES, ("严格", "内容"), strict=True):
        total = summary[mode]
        for name, row in [("合计", total), *sorted(total["by_kind"].items())]:
            lines.append(
                f"|{label}|{name}|{row['groups']}|{row['reward_diff']}|{row['kept']}|"
                f"{row['format_only']}|{row['all8']}|{row['all_zero']}|{row['pending']}|"
            )
    lines.extend(
        [
            "",
            "判分齐全且至少两条可比较回答的内容得分差超过 1e−6 时，保留对应的可答题。待判组不计入零分或入选组。表中各列有重叠。",
            "",
            "每套口径分别保存逐条评分、逐题分类和候选输入标识。预筛优势仅供诊断，训练时需要重新采样计算。",
        ]
    )
    return "\n".join(lines) + "\n"


def write_report(rows, judge, out: Path) -> dict:
    """Write per-draw audits, classifications and input IDs only for selected groups."""
    if judge.transport is not None:
        raise ValueError("Report generation requires an offline judge")
    totals = {m: Counter() for m in MODES}
    kinds = {m: defaultdict(Counter) for m in MODES}
    reasons = {m: Counter() for m in MODES}
    routes = {m: Counter() for m in MODES}
    seen = set()
    with ExitStack() as stack:
        streams = {
            (m, name): stack.enter_context(
                (out / f"{m}_{name}.jsonl").open("x", encoding="utf-8")
            )
            for m in MODES
            for name in ("scores", "groups", "candidates")
        }
        for qid, question in groupby(rows, key=lambda x: x[0]["qid"]):
            if qid in seen:
                raise ValueError(f"Noncontiguous question {qid}")
            seen.add(qid)
            match = _KIND.search(qid)
            kind = match[1] if match else "unknown"
            scores = {m: [] for m in MODES}
            for raw, ref in question:
                pair = score_both(raw, ref, judge)
                extracted = (
                    pair[0]["route"] == "format" and pair[1]["route"] != "format"
                )
                for m, score in zip(MODES, pair, strict=True):
                    if score["qid"] != qid or score["draw_id"] != raw["draw_id"]:
                        raise ValueError(f"Scored draw mismatch for {qid}")
                    audit = {
                        **score,
                        "mode": m,
                        "kind": kind,
                        "tail_extracted": m == "content" and extracted,
                    }
                    scores[m].append(audit)
                    routes[m][score["route"]] += 1
                    _emit(streams[m, "scores"], audit)
            for m in MODES:
                group = classify(scores[m])
                counts = _counts(group, scores[m])
                totals[m].update(counts)
                kinds[m][kind].update(counts)
                reasons[m][group["reason"]] += 1
                _emit(streams[m, "groups"], {**group, "kind": kind, "mode": m})
                if group["keep"]:
                    ids = {
                        k: group[k]
                        for k in ("qid", "run_id", "variant_uid", "sampling_sha")
                    }
                    _emit(streams[m, "candidates"], {**ids, "kind": kind, "mode": m})
    if not seen:
        raise ValueError("No draws to report")
    result = {
        m: {
            **totals[m],
            "by_kind": dict(kinds[m]),
            "reasons": reasons[m],
            "routes": routes[m],
        }
        for m in MODES
    }
    with (out / "summary.md").open("x", encoding="utf-8") as stream:
        stream.write(_markdown(result))
    with (out / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return result
