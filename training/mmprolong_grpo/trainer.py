"""Independent batch adapter for the MMProLong ORM. Importing it never opens a service."""

import json
import math
import os
import re
from collections import Counter
from pathlib import Path

from .reward_v3.judge import Judge
from .reward_v3.scoring import (
    digest,
    reward_sha,
    score,
    strict_json,
    validate_reference,
)


def solution(
    ref, *, data_version, variant, pages, input_sha, row_index, judge, discount=0.10
):
    """Construct only the side-channel score envelope, never a policy prompt."""
    validate_reference(ref)
    if (
        variant not in (("T1", "T2") if ref["answerable"] else ("U",))
        or not isinstance(pages, list)
        or not pages
        or any(type(p) != int or p < 0 for p in pages)
        or pages != sorted(set(pages))
        or type(row_index) != int
        or row_index < 0
        or not isinstance(data_version, str)
        or not data_version
        or not isinstance(input_sha, str)
        or len(input_sha) != 64
        or set(input_sha) - set("0123456789abcdef")
    ):
        raise ValueError("invalid variant")
    ref_sha = digest(ref)
    uid = digest([data_version, ref["qid"], variant, pages, input_sha, ref_sha])
    return json.dumps(
        {
            "reference": ref,
            "data_version": data_version,
            "variant": variant,
            "pages": pages,
            "input_sha": input_sha,
            "ref_sha": ref_sha,
            "variant_uid": uid,
            "row_index": row_index,
            "reward_sha": reward_sha(judge, discount),
        },
        ensure_ascii=False,
        allow_nan=False,
    )


def batch(
    completions,
    solutions,
    *,
    request_id,
    finish_reason,
    is_truncated,
    judge,
    discount=0.1,
    messages=None,
):
    n = len(completions)
    if n == 0 or any(
        not isinstance(seq, (list, tuple)) or len(seq) != n
        for seq in (solutions, request_id, finish_reason, is_truncated)
    ):
        raise ValueError("mismatched rollout batch")
    if messages is not None and len(messages) != n:
        raise ValueError("mismatched messages")
    if len(set(request_id)) != n or not all(
        isinstance(k, str) and k for k in request_id
    ):
        raise ValueError("invalid request_id")
    rows = []
    for i, raw in enumerate(solutions):
        env = strict_json(raw)
        params = {
            k: env[k]
            for k in ("data_version", "variant", "pages", "input_sha", "row_index")
        }
        ref = env["reference"]
        expected = solution(ref, **params, judge=judge, discount=discount)
        if env != strict_json(expected):
            raise ValueError("stale or invalid solution")
        if messages is not None:
            users = [m["content"] for m in messages[i] if m["role"] == "user"]
            prefix = "Question: " + ref["question"]
            if len(users) != 1 or not users[0].startswith(prefix + "page_index="):
                raise ValueError("reference and prompt disagree")
            pages = re.findall(
                r"page_index=(\d+) full page image:", users[0][len(prefix) :]
            )
            if list(map(int, pages)) != params["pages"]:
                raise ValueError("reference and evidence pages disagree")
        if type(is_truncated[i]) is not bool or not isinstance(completions[i], str):
            raise ValueError("incomplete runtime metadata")
        rec = score(
            completions[i],
            ref,
            finish_reason=finish_reason[i],
            is_truncated=is_truncated[i],
            judge=judge,
            discount=discount,
        )
        rec.update(
            params,
            variant_uid=env["variant_uid"],
            request_id=request_id[i],
            completion=completions[i],
        )
        rows.append(rec)
    return rows


def _record(parts, step):
    root = Path(os.environ["MMPROLONG_REPORT"]).resolve()
    if "mmprolong_grpo" not in root.parts:
        raise ValueError(
            "MMPROLONG_REPORT must point inside a dedicated mmprolong_grpo run"
        )
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    errors = []
    slots = Counter()
    for rank, (local, error) in enumerate(parts):
        if error:
            errors.append(f"rank {rank} {error}")
        for row in local:
            uid = row["variant_uid"]
            row.update(rank=rank, draw_id=slots[uid])
            slots[uid] += 1
            rows.append(row)
    if len({r["request_id"] for r in rows}) != len(rows):
        errors.append("duplicate request_id")
    for field in ("reward_sha", "data_version"):
        if len({r[field] for r in rows}) > 1:
            errors.append(f"inconsistent {field}")
    if any(r["reward"] is None or not math.isfinite(r["reward"]) for r in rows):
        errors.append("unresolved rewards")
    name = "failed_v3.jsonl" if errors else "rewards_v3.jsonl"
    with (root / name).open("a") as stream:
        print(
            json.dumps({"step": step, "rows": rows, "errors": errors}, allow_nan=False),
            file=stream,
        )
        stream.flush()
        os.fsync(stream.fileno())
    if errors:
        raise RuntimeError(" | ".join(errors))


def rewards(completions, solutions, trainer_state, kwargs, dist):
    # Every rank must join the same collectives, including after a local failure.
    active = dist.is_initialized()
    rank = dist.get_rank() if active else 0
    local, error = [], None
    try:
        local = batch(
            completions,
            solutions,
            judge=Judge.from_env(),
            discount=float(os.getenv("MMPROLONG_STRUCTURE_DISCOUNT", "0.10")),
            request_id=kwargs["request_id"],
            finish_reason=kwargs["finish_reason"],
            is_truncated=kwargs["is_truncated"],
            messages=kwargs["messages"],
        )
    except Exception as exc:  # noqa: BLE001 - every rank joins the same collective
        error = f"{type(exc).__name__} {exc}"
    parts = [(local, error)]
    if active:
        parts = [None] * dist.get_world_size()
        dist.all_gather_object(parts, (local, error))
    failed = [None]
    if rank == 0:
        try:
            _record(parts, getattr(trainer_state, "global_step", None))
        except Exception as exc:  # noqa: BLE001 - propagate logging failures to all ranks
            failed[0] = f"{type(exc).__name__} {exc}"
    if active:
        dist.broadcast_object_list(failed, src=0)
    if failed[0]:
        raise RuntimeError("Hybrid v3 stopped before update. " + failed[0])
    return [r["reward"] for r in local]
