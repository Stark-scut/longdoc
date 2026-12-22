"""Classify scored frozen-policy draws. No generation or optimizer logic here."""

import math
import statistics
from collections import Counter

from ..reward_v3.scoring import digest

EPS = 1e-6
IDENTITY = (
    "run_id",
    "variant_uid",
    "sampling_sha",
    "qid",
    "ref_sha",
    "reward_sha",
    "answerable",
)


def _summary(xs):
    return {
        "n": len(xs),
        "min": min(xs, default=None),
        "max": max(xs, default=None),
        "mean": statistics.mean(xs) if xs else None,
        "std": statistics.stdev(xs) if len(xs) > 1 else None,
        "spread": max(xs) - min(xs) if len(xs) > 1 else None,
    }


def classify(rows, *, min_comparable=2):
    """One exact input, eight original slots. Missing/faulty slots never become negatives."""
    if type(min_comparable) is not int or not 2 <= min_comparable <= 8:
        raise ValueError("invalid comparison threshold")
    if not rows:
        raise ValueError("no group identity")
    key = {k: rows[0][k] for k in IDENTITY}
    if (
        not all(isinstance(key[k], str) and key[k] for k in IDENTITY[:-1])
        or type(key["answerable"]) is not bool
        or any(any(r[k] != v for k, v in key.items()) for r in rows)
    ):
        raise ValueError("inconsistent rollout identity")
    slots = [r["draw_id"] for r in rows]
    if any(type(i) is not int or not 0 <= i < 8 for i in slots) or len(
        set(slots)
    ) != len(slots):
        raise ValueError("invalid or duplicate draw_id")
    result = {
        **key,
        "screen_sha": digest(["v3.content.1", min_comparable, EPS]),
        "keep": False,
        "reason": "pending",
        "missing": sorted(set(range(8)) - set(slots)),
        "unscored": sorted(r["draw_id"] for r in rows if r["reward"] is None),
    }
    if result["missing"] or result["unscored"]:
        return result
    rows = sorted(rows, key=lambda r: r["draw_id"])
    rewards = [r["reward"] for r in rows]
    if not all(
        type(x) in (int, float) and math.isfinite(x) and -0.1 <= x <= 1 for x in rewards
    ):
        raise ValueError("invalid reward")
    valid = [r["content_score"] for r in rows if r["comparable"]]
    if any(not isinstance(v, (float, int)) or not 0 <= v <= 1 for v in valid):
        raise ValueError("invalid content score")
    c = _summary(valid)
    stats = _summary(rewards)
    routes = Counter(r["route"] for r in rows)
    result.update(
        reward=stats,
        content=c,
        routes=dict(routes),
        full=valid.count(1),
        zero=valid.count(0),
        partial=sum(0 < x < 1 for x in valid),
        low_support=2 <= len(valid) < 4,
        advantages=[(v - stats["mean"]) / (stats["std"] + 1e-4) for v in rewards],
    )
    normal = [r for r in rows if r["route"] not in ("format", "truncated")]
    if stats["spread"] <= EPS:
        reason = "uniform"
    elif key["answerable"] and len(valid) >= min_comparable and c["spread"] > EPS:
        reason = "content"
    elif not key["answerable"] and routes["correct_refusal"] and routes["false_answer"]:
        reason = "u_status"
    elif normal and len(normal) < 8 and len({r["reward"] for r in normal}) == 1:
        reason = "format_only"
    elif (
        valid
        and c["min"] == c["max"]
        and len(valid) + routes["false_refusal"] == 8
        and routes["false_refusal"]
    ):
        reason = "a_status_only"
    elif (
        valid
        and c["min"] == c["max"]
        and all(
            r["comparable"]
            or r["route"] in ("binding", "shape")
            or (r["recovered"] and r["content_score"] == valid[0])
            for r in rows
        )
    ):
        reason = "structure_only"
    else:
        reason = "other"
    result.update(reason=reason, keep=reason in {"content", "u_status"})
    return result
