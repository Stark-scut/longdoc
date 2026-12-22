"""Validate frozen pilot exports and enumerate their text-only Judge v3 requests."""

import json
import re
from collections import Counter

from . import batch_inputs, remaining_inputs, rollout
from .reward_v3.judge import Judge, JudgePending
from .reward_v3.scoring import decode, digest, score
from .throughput.inputs import RELEASE, N

_DECODER = json.JSONDecoder()
_TASK = tuple[dict, tuple[int, int] | None, dict]
_GROUP_KEYS = ("run_id", "variant_uid", "sampling_sha", "draw_id")


def _checked_draws(store, refs):
    """Match every exported sample to its validated group and original reply."""
    if not store.done.is_file() or store.pending():
        raise ValueError(f"Incomplete rollout batch: {store.root}")
    done = json.loads(store.done.read_text())
    if done["questions"] != len(store.rows) or done["rollouts"] != len(store.rows) * N:
        raise ValueError("Incorrect DONE totals")
    finishes = Counter()
    with store.final.open() as f:
        for i, row in enumerate(store.rows):
            ref = refs[row["qid"]]
            if digest(ref) != row["ref_sha"]:
                raise ValueError(f"Reference changed: {row['qid']}")
            keys = store.keys(i)
            record = store.read(i)
            reply = record["response"]
            for choice in sorted(reply["choices"], key=lambda c: c["index"]):
                raw = json.loads(f.readline())
                slot = choice["index"]
                if (
                    any(
                        raw[k] != v or type(raw[k]) is not type(v)
                        for k, v in keys.items()
                    )
                    or type(raw["draw_id"]) is not int
                    or raw["draw_id"] != slot
                    or raw["sample_seed"] != row["seed"] + slot
                    or raw["pages"] != row["pages"]
                    or raw["server"] != record["server"]
                    or raw["gpu"] != record["gpu"]
                    or raw["request_id"] != reply["id"]
                    or raw["completion"] != choice["message"]["content"]
                    or raw["finish_reason"] != choice["finish_reason"]
                    or raw["is_truncated"] is not (choice["finish_reason"] == "length")
                ):
                    raise ValueError(f"Export mismatch at {row['qid']} slot {slot}")
                finishes[raw["finish_reason"]] += 1
                yield raw, ref
        if f.read().strip() or finishes != done["finish_reasons"]:
            raise ValueError("Unexpected trailing draws or finish counts")


def load_rows(*, remaining=False) -> list[tuple[dict, dict]]:
    if remaining:
        stores = [remaining_inputs.load()]
        count = remaining_inputs.COUNT
        # Different questions from the same document are expected in this batch.
        keys = ("qid", "seed")
    else:
        stores = [
            rollout._load(root, verify_images=False, batch=n)
            for root, n in ((rollout.ROOT, 1000), (batch_inputs.ROOT, 4000))
        ]
        count = 5000
        keys = ("qid", "document_id", "group_id", "seed")
    inputs = [r for store in stores for r in store.rows]
    for key in keys:
        if len(inputs) != count or len({r[key] for r in inputs}) != count:
            raise ValueError(f"Missing or duplicate rollout {key}")
    ids = {r["qid"] for r in inputs}
    with (RELEASE / "train_candidates.jsonl").open() as f:
        refs = {r["qid"]: r["reference"] for r in map(json.loads, f) if r["qid"] in ids}
    draws = [pair for store in stores for pair in _checked_draws(store, refs)]
    if len(draws) != count * N or len({r["request_id"] for r, _ in draws}) != count:
        raise ValueError("Missing or duplicate rollout replies")
    return draws


def extract_tail(text: str) -> str | None:
    """Allow a single valid v5c object at the end, optionally closing a code fence."""
    text = text.strip()
    candidate = None
    for opening in re.finditer(r"\{", text):
        try:
            _, end = _DECODER.raw_decode(text, opening.start())
            chunk = text[opening.start() : end]
            decode(chunk)
        except (TypeError, ValueError, RecursionError):
            continue
        if candidate is not None or text[end:].strip() not in ("", "```"):
            return None
        candidate = chunk
    return candidate


def score_both(raw, ref, judge) -> tuple[dict, dict]:
    """Retain strict rewards. The second view only re-parses format failures."""

    def evaluate(text):
        result = score(
            text,
            ref,
            finish_reason=raw["finish_reason"],
            is_truncated=raw["is_truncated"],
            judge=judge,
        )
        result.update({k: raw[k] for k in _GROUP_KEYS})
        return result

    strict = evaluate(raw["completion"])
    tail = extract_tail(raw["completion"]) if strict["route"] == "format" else None
    return strict, evaluate(tail) if tail is not None else strict.copy()


class _Inventory(Judge):
    """Use the native cache-key path without access to a cache or transport."""

    def __init__(self, source):
        super().__init__(
            model=source.model,
            max_context=source.max_context,
            count_tokens=source.count_tokens,
            delays=source.delays,
        )
        # The fingerprint binds the supplied Judge's version as well as its model.
        self.fingerprint = source.fingerprint
        self.tasks: dict[str, _TASK] = {}

    def _run(self, data, shape, context):
        try:
            super()._run(data, shape, context)
        except JudgePending as exc:
            if str(exc) != "cache_miss":
                raise
            key = self.events[-1]["key"]
            self.tasks.setdefault(key, (data, shape, context))
            # A missing verdict must not stop discovery of later slots/blocks.
            # These return values are discarded and never used for scoring.
            return [] if shape is not None else False
        raise RuntimeError("Expected an offline Judge with no cache")


def inventory(rows, judge) -> dict[str, _TASK]:
    collector = _Inventory(judge)
    for raw, ref in rows:
        score_both(raw, ref, collector)
    return collector.tasks
