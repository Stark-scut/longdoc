"""Strict v5c parser and MMProLong Hybrid Reward v3, independent of any trainer."""

import hashlib
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from .atoms import match_atom, validate_atom
from .judge import Judge, JudgePending

SCHEMA = "mmprolong.reference.v3"
EMPTY_THINK = "<think>\n\n</think>\n\n"
RESERVED = re.compile(
    r"<\|[^>]*\|>|</?(?:image|audio|video|think|tool_call|tool_response)>"
)
RELATIONS = {
    "unanswerable": ("none", {"none"}),
    "single": ("scalar", {"none"}),
    "ordered": ("array", {"position"}),
    "unordered": ("array", {"none"}),
    "fields": ("array", {"position", "label", "either"}),
}


def digest(value):
    data = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(data.encode()).hexdigest()


@lru_cache(maxsize=1)
def implementation_sha():
    root = Path(__file__).parent
    return digest(
        {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("atoms.py", "scoring.py", "judge.py")
        }
    )


def reward_sha(judge, discount=0.1):
    if type(discount) not in (int, float) or not 0 <= discount < 1:
        raise ValueError("invalid discount")
    return digest([implementation_sha(), judge.fingerprint, float(discount)])


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate_key")
    return obj


def _constant(_):
    raise ValueError("nonfinite")


def strict_json(raw):
    return json.loads(raw, object_pairs_hook=_object, parse_constant=_constant)


def clean_text(value):
    return (
        isinstance(value, str)
        and bool(value.strip())
        and not RESERVED.search(value)
        and not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]", value)
    )


def decode(raw):
    if not isinstance(raw, str):
        raise TypeError("not_text")
    raw = raw.strip().removeprefix(EMPTY_THINK).strip()
    if len(raw) > 131072:
        raise ValueError("too_long")
    try:
        obj = strict_json(raw)
    except (json.JSONDecodeError, RecursionError) as e:
        raise ValueError("json") from e
    if not isinstance(obj, dict) or not clean_text(obj.get("analysis")):
        raise ValueError("analysis")
    status = obj.get("status")
    if status not in ("answerable", "insufficient"):
        raise ValueError("status")
    key = "answer" if status == "answerable" else "missing"
    if list(obj) != ["analysis", "status", key]:
        raise ValueError("fields_or_order")
    value = obj[key]
    if isinstance(value, list) and value and all(map(clean_text, value)):
        return status, value
    if key == "answer" and clean_text(value):
        return status, value
    raise ValueError("answer_type")


def _norm(text):
    return unicodedata.normalize("NFC", text.strip())


def _labels(items):
    result = {}
    for j, item in enumerate(items):
        role = item["role"]
        aliases = item.get("labels", [])
        if not isinstance(aliases, list):
            raise TypeError("invalid_labels")
        for label in [role, *aliases]:
            if not clean_text(label):
                raise ValueError("missing_role")
            key = _norm(label).casefold()
            if result.setdefault(key, j) != j:
                raise ValueError("ambiguous_role")
    return result


def validate_reference(ref):
    if (
        not isinstance(ref, dict)
        or ref.get("schema") != SCHEMA
        or not all(clean_text(ref.get(k)) for k in ("qid", "question"))
    ):
        raise ValueError("reference_identity")
    rel = ref.get("relation")
    if rel not in RELATIONS:
        raise ValueError("unknown_relation")
    shape, bindings = RELATIONS[rel]
    if (
        ref.get("shape") != shape
        or ref.get("binding") not in bindings
        or ref.get("answerable") is not (rel != "unanswerable")
    ):
        raise ValueError("reference_shape")
    items = ref.get("items")
    if (
        not isinstance(items, list)
        or not 0 <= len(items) <= 8
        or (
            (shape == "none" and items)
            or (shape == "scalar" and len(items) != 1)
            or (shape == "array" and not items)
        )
    ):
        raise ValueError("reference_arity")
    if rel == "fields":
        _labels(items)
    for j, item in enumerate(items):
        if (
            not isinstance(item, dict)
            or not {"display", "type", "aliases", "role"} <= item.keys()
        ):
            raise ValueError("atom_schema")
        if not isinstance(item["aliases"], list) or not all(
            map(clean_text, [item["display"], *item["aliases"]])
        ):
            raise ValueError("atom_text")
        validate_atom(item)
        if match_atom(item, item["display"]) is not True:
            raise ValueError("atom_self_check")
        if rel == "unordered":
            for other in items[:j]:
                for src, dst in ((item, other), (other, item)):
                    if any(
                        match_atom(dst, v) is True
                        for v in [src["display"], *src["aliases"]]
                    ):
                        raise ValueError("overlapping_set_items")


def reference_completion(ref):
    if not ref["answerable"]:
        obj = {
            "analysis": "check",
            "status": "insufficient",
            "missing": ["required fact"],
        }
    else:
        values = [item["display"] for item in ref["items"]]
        if ref["binding"] == "label":
            values = [f"{item['role']}: {v}" for item, v in zip(ref["items"], values)]
        obj = {
            "analysis": "check",
            "status": "answerable",
            "answer": values[0] if ref["shape"] == "scalar" else values,
        }
    return json.dumps(obj, ensure_ascii=False)


def _bound(ref, values):
    """Map predictions to legal reference slots. None denotes a binding violation."""
    items = ref["items"]
    if ref["relation"] != "fields":
        return [(i, i, v) for i, v in enumerate(values[: len(items)])]
    labels = _labels(items)
    binding = ref["binding"]
    pairs = []
    seen = set()
    modes = set()
    for i, v in enumerate(values):
        slot = None
        v = _norm(v)
        # An equation or ticker may itself contain a registered label.
        # Preserve the whole atomic value, including on a slot swap.
        if binding != "label" and any(
            v in (item["display"], *item["aliases"]) for item in items
        ):
            modes.add("position")
            if len(modes) > 1:
                return None
            if i < len(items):
                seen.add(i)
                pairs.append((i, i, v))
            continue
        # Only a complete registered label before a separator is a binding.
        for split in reversed(list(re.finditer(r"[:：=]", v))):
            candidate = v[: split.start()].strip().casefold()
            if candidate in labels:
                slot = labels[candidate]
                v = v[split.end() :].strip()
                break
        if slot is not None:
            modes.add("label")
            if not v or (binding == "position" and slot != i):
                return None
        else:
            modes.add("position")
            if binding == "label" or re.match(
                r"^[^\W\d][\w .()/\-]{0,79}\s*[:：=](?!//)", v
            ):
                return None
            if i >= len(items):
                continue
            slot = i
        if slot in seen or len(modes) > 1:
            return None
        seen.add(slot)
        pairs.append((i, slot, v))
    return pairs


def _best(edges):
    """Bounded bipartite assignment. At most 8 reference slots and 32 predictions.
    Maximize cardinality, then rule matches, then deterministic index order.
    """
    states = {0: (0, ())}
    for i, row in sorted(edges.items()):
        next_states = states.copy()
        for mask, (cost, pairs) in states.items():
            for j, route in sorted(row.items()):
                bit = 1 << j
                if mask & bit:
                    continue
                new = (cost + int(route == "judge"), pairs + ((i, j, route),))
                prev = next_states.get(mask | bit)
                if prev is None or new < prev:
                    next_states[mask | bit] = new
        states = next_states
    return min(states.values(), key=lambda x: (-len(x[1]), x))[1]


def _set_matches(values, items, question, judge, context):
    edges = {}
    unknown = set()
    seen = set()
    for i, v in enumerate(values):
        key = _norm(v)
        if key in seen:
            continue
        seen.add(key)
        for j, item in enumerate(items):
            verdict = match_atom(item, v)
            if verdict is True:
                edges.setdefault(i, {})[j] = "rule"
            elif verdict is None:
                unknown.add((i, j))
    matched = _best(edges)
    if unknown and len(matched) < min(len(seen), len(items)):
        # Do not freeze a greedy partial match before resolving alternate edges.
        ps = sorted({i for i, j in unknown})
        rs = sorted({j for i, j in unknown})
        pairs = judge.pairs(
            question,
            [values[i] for i in ps],
            [items[j]["display"] for j in rs],
            context={**context, "pred": ps, "ref": rs},
        )
        for pi, rj in pairs:
            i, j = ps[pi], rs[rj]
            if (i, j) in unknown:
                edges.setdefault(i, {})[j] = "judge"
        matched = _best(edges)
    return matched


def score(
    completion,
    reference,
    *,
    finish_reason,
    is_truncated=None,
    judge=None,
    discount=0.10,
):
    """Return a JSON-safe audit record. Infrastructure errors never earn a policy reward."""
    ref = reference
    validate_reference(ref)
    if judge is None:
        judge = Judge()  # never reads service configuration implicitly
    judge.clear_events()
    ctx = {"ref_sha": digest(ref), "reward_sha": reward_sha(judge, discount)}
    rec = dict(
        ctx,
        qid=ref["qid"],
        answerable=ref["answerable"],
        finish_reason=finish_reason,
        truncated=finish_reason == "length",
        json_valid=None,
        status=None,
        status_ok=None,
        raw_shape=None,
        shape_ok=None,
        binding_ok=None,
        recovered=False,
        comparable=False,
        expected=len(ref["items"]),
        predicted=None,
        matched=None,
        item_results=[],
        content_score=None,
        error=None,
    )

    def end(route, reward, error=None):
        rec.update(
            route=route, reward=reward, error=error, judge_events=list(judge.events)
        )
        return rec

    if finish_reason not in ("stop", "length") or (
        is_truncated is not None and is_truncated is not rec["truncated"]
    ):
        return end("engine_error", None, "finish_reason")
    if rec["truncated"]:
        return end("truncated", -0.1)
    try:
        status, value = decode(completion)
    except (TypeError, ValueError) as error:
        rec["json_valid"] = False
        return end("format", -0.1, str(error))
    answering = status == "answerable"
    is_array = isinstance(value, list)
    values = value if is_array else [value]
    rec.update(
        json_valid=True,
        status_text_conflict=answering
        and any(
            _norm(v).casefold().rstrip(".")
            in {"not answerable", "insufficient", "unanswerable"}
            for v in values
        ),
        status=status,
        status_ok=answering == ref["answerable"],
        raw_shape=("array" if is_array else "scalar") if answering else "none",
        predicted=len(values) if answering else 0,
    )
    if answering and len(values) > 32:
        return end("over_limit", 0.0)
    if not ref["answerable"]:
        return end(
            "false_answer" if answering else "correct_refusal", float(not answering)
        )
    if not answering:
        return end("false_refusal", 0.0)
    rec["shape_ok"] = ref["shape"] == rec["raw_shape"]
    if not rec["shape_ok"]:
        if ref["shape"] == "scalar" and is_array and len(values) == 1:
            rec["recovered"] = True
        else:
            return end("shape", 0.0)
    items = ref["items"]
    if ref["shape"] == "scalar" and len(values) == 1:
        s = values[0].strip()
        if (
            s.startswith("[")
            and s.endswith("]")
            and re.match(r"""\[\s*['"]""", s)
            and s not in (items[0]["display"], *items[0]["aliases"])
        ):
            rec.update(shape_ok=False, recovered=False)
            return end("shape", 0.0)
    q = ref["question"]
    rec["binding_ok"] = True
    try:
        if ref["relation"] == "unordered":
            matched = _set_matches(values, items, q, judge, ctx)
        else:
            bound = _bound(ref, values)
            if bound is None:
                rec["binding_ok"] = False
                return end("binding", 0.0)
            matched = []
            for i, j, v in bound:
                item = items[j]
                result = match_atom(item, v)
                route = "rule"
                if result is None and any(
                    k != j and match_atom(other, v) is True
                    for k, other in enumerate(items)
                ):
                    # A known distinct value from another slot cannot be
                    # reassigned by a semantic judge. Equal slots already match.
                    result = False
                if result is None:
                    route = "judge"
                    result = judge.binary(
                        q,
                        item["role"],
                        v,
                        item["display"],
                        context={**ctx, "pred": i, "ref": j},
                    )
                if result:
                    matched.append((i, j, route))
    except JudgePending as e:
        return end("pending", None, str(e))
    content = 2 * len(matched) / (len(values) + len(items))
    rec.update(
        content_score=content,
        matched=len(matched),
        comparable=not rec["recovered"],
        item_results=[
            {"prediction": i, "reference": j, "via": path} for i, j, path in matched
        ],
        unmatched_predictions=sorted(
            set(range(len(values))) - {i for i, _, _ in matched}
        ),
        unmatched_references=sorted(
            set(range(len(items))) - {j for _, j, _ in matched}
        ),
    )
    if rec["recovered"]:
        return end("recovered", content * (1 - discount))
    return end(ref["relation"], content)
