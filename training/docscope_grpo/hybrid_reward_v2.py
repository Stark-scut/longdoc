"""Typed DocScope GRPO scores. Only unresolved final answers reach a judge."""

import json
import re
import unicodedata

from .hybrid_reward import decode
from .quantity_reward import equivalent, parse
from .reward import number
from .structured_answers import SCHEMA

DASHES = str.maketrans(
    {"–": "-", "—": "-", "−": "-", "‑": "-", "’": "'", "“": '"', "”": '"'}
)
DELIM = re.compile(r"\s*(?:[,;、\n]|\s+and\s+)\s*(?:and\s+)?", re.IGNORECASE)
RANK = re.compile(r"\s*(?:>|→|;|\n)\s*")


def norm(value, *, literal=False):
    s = unicodedata.normalize("NFKC", value).translate(DASHES).strip().removesuffix(".")
    s = " ".join(s.split())
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        s = s[1:-1].strip()
    if literal:
        return s
    return re.sub(r"\s*([/,:<>-])\s*", r"\1", s.casefold())


def same_literal(a, b, kind):
    if kind == "unit_literal":
        return "".join(norm(a, literal=True).split()) == "".join(
            norm(b, literal=True).split()
        )
    strict = kind == "identifier"
    return norm(a, literal=strict) == norm(b, literal=strict)


def amount_equal(answer, gold, rule, question):
    if "in_question_units" in rule and number(answer) == number(
        rule["in_question_units"]
    ):
        return True
    if rule["unit"] == "percent":
        candidate = parse(answer)
        if not candidate:
            return False
        if candidate.unit == "number":
            return bool(
                rule["allow_bare_percent"]
                and candidate.factor == 1
                and candidate.value == parse(gold).value
            )
    return equivalent(answer, gold, question)


def field_score(values, ref):
    roles = ref["roles"]
    if len(roles) != len(values):
        return False
    bound = {}
    labels = {norm(role): k for k, role in enumerate(roles)}
    for pos, pred in enumerate(values):
        # Explicit labels can be reordered. Bare values follow question order.
        label = re.fullmatch(r"\s*(.+?)\s*[:=：]\s*(.+?)\s*", pred)
        if label:
            k = labels.get(norm(label[1]))
            pred = label[2]
        else:
            k = next(
                (
                    i
                    for i, role in enumerate(roles)
                    if norm(pred).endswith(" " + norm(role))
                ),
                None,
            )
            if k is not None:
                pred = pred.strip()[: -len(roles[k])].strip()
            elif ref["require_roles"]:
                return False
            else:
                k = pos
        if k is None or k in bound:
            return False
        bound[k] = pred
    for k, (target, rule) in enumerate(
        zip(ref["gold"], ref["field_rules"], strict=True)
    ):
        if rule:
            if not amount_equal(bound[k], target, rule, ref["question"]):
                return False
        elif norm(target) != norm(bound[k]):
            return False
    return True


def split_list(text, known):
    """Prefer the longest known item, preserving comma/and inside a reference."""
    if norm(text) in known:
        return [text]
    parts, start = [], 0
    seps = list(DELIM.finditer(text))
    if len(seps) > 128:
        return [text]
    while start < len(text):
        if norm(text[start:]) in known:
            parts.append(text[start:])
            break
        cuts = [m for m in seps if m.start() >= start]
        if not cuts:
            parts.append(text[start:])
            break
        sep = next(
            (m for m in reversed(cuts) if norm(text[start : m.start()]) in known),
            cuts[0],
        )
        parts.append(text[start : sep.start()])
        start = sep.end()
    return parts


def split_answer(pred, ref, known):
    if isinstance(pred, list):
        return pred
    if pred.strip().startswith("["):
        try:
            array = json.loads(pred)
        except (ValueError, RecursionError):
            array = None
        if (
            isinstance(array, list)
            and array
            and all(isinstance(x, str) and x.strip() for x in array)
        ):
            return array
    if ref["kind"] == "ordered" and RANK.search(pred):
        return RANK.split(pred.strip())
    if ref["kind"] == "fields":
        # Keep thousands separators and ranges intact.
        return re.split(
            r"\s*(?:;|\n|,(?!\d{3}(?:\D|$))|\band\b)\s*",
            pred.strip(),
            flags=re.IGNORECASE,
        )
    return split_list(pred.strip(), known)


def score(text, ref, judge=None):
    """Return a diagnostic record. None is pending, never a numerical reward."""
    if ref.get("schema") != SCHEMA:
        raise ValueError("Expected structured DocScope solution v2")
    meta = {"qid": ref["qid"], "kind": ref["kind"], "bench_row": ref.get("bench_row")}

    def done(value, route, **kw):
        return dict(
            **meta, score=None if value is None else float(value), route=route, **kw
        )

    obj = decode(text)
    if obj is None:
        return done(-0.1, "format")
    if obj["status"] == "insufficient":
        return done(not ref["is_answerable"], "insufficient")
    if not ref["is_answerable"]:
        return done(0, "false_answer")
    value, gold, kind = obj["answer"], ref["gold"], ref["kind"]
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if isinstance(value, str) and any(
        same_literal(value, a, kind) for a in ref["aliases"]
    ):
        if kind == "unordered":
            return done(
                1,
                "list_source",
                matched=len(gold),
                predicted=len(gold),
                expected=len(gold),
            )
        return done(1, "alias")

    if kind == "fields":
        return done(field_score(split_answer(value, ref, {}), ref), "fields")
    if kind in {"ordered", "unordered"}:
        known = {
            norm(a): i
            for i, (g, alternatives) in enumerate(
                zip(gold, ref["item_aliases"], strict=True)
            )
            for a in [g, *alternatives]
        }
        pred = split_answer(value, ref, known)
        if kind == "ordered":
            # A correct set in the wrong order is not a correct ranking.
            indices = [known.get(norm(re.sub(r"^\s*\d+[.)]\s*", "", p))) for p in pred]
            return done(indices == list(range(len(gold))), "ordered")
        exact = {known[norm(p)] for p in pred if norm(p) in known}
        left = [g for i, g in enumerate(gold) if i not in exact]
        # Duplicates remain in the F1 denominator. Never reuse them for another match.
        unknown = {norm(p): p for p in pred if norm(p) and norm(p) not in known}
        matched = len(exact)
        details = {
            "predicted": len(pred),
            "expected": len(gold),
            "rule_matched": matched,
        }
        route = "list_rule"
        if left and unknown and not ref["literal_items"]:
            candidates = list(unknown.values())
            if judge is None:
                return done(None, "pending_list", **details)
            result, info = judge(ref, left, candidates)
            matched += len(result)
            details.update(info)
            route = "list_judge"
        if not 0 <= matched <= min(len(gold), len(pred)):
            raise ValueError("Unvalidated matching count")
        return done(
            2 * matched / (len(gold) + len(pred)), route, matched=matched, **details
        )

    # Multiple independent guesses must not win a single-answer question.
    if not isinstance(value, str):
        return done(0, "extra_answers")
    if kind == "quantity":
        return done(amount_equal(value, gold, ref, ref["question"]), "quantity")
    if kind in {"date", "range", "identifier", "unit_literal", "boolean"}:
        return done(same_literal(value, gold, kind), kind)
    if kind != "text":
        raise ValueError(f"Unknown route {kind}")
    if same_literal(value, gold, kind):
        return done(1, "exact")
    if judge is None:
        return done(None, "pending_text")
    result, info = judge(ref, gold, value)
    return done(result, "text_judge", **info)
