"""Build conservative MMProLong reference candidates from source labels only.

Never apply the Python-list recovery path to a model completion. A ValueError
carries a stable review reason, never a replacement answer.
"""

from __future__ import annotations

import ast
import json
import re
import unicodedata
import warnings

from ..reward_v3.atoms import infer_atom, match_atom


class _Number(str):
    """Keep the exact source spelling, including signed zeros and exponents."""


_LITERAL = re.compile(
    r"""'(?:[^'\\\r\n]|\\.)*'|"(?:[^"\\\r\n]|\\.)*"|"""
    r"""[+-]?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"""
)
_BAD = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff\ufffd]|<\|[^<>]*\|>|</?(?:image|video|audio)>"
)
_MAX_RAW = 8192
_MAX_ELEMENTS = 256


def _python_list(raw: str) -> list:
    # Lexical grammar admits only quoted strings and individual decimal tokens.
    # Parse a single bounded string token at a time to decode Python escapes.
    # No expressions, comments, names, implicit concatenation or nested syntax.
    out = []
    start = 1
    while start < len(raw) - 1:
        while raw[start].isspace():
            start += 1
        if start == len(raw) - 1:
            break
        m = _LITERAL.match(raw, start)
        if not m or len(out) >= _MAX_ELEMENTS:
            raise ValueError("list_syntax")
        literal = m.group()
        if literal[0] in ("'", '"') and "\\" not in literal:
            out.append(literal[1:-1])
        elif literal[0] in ("'", '"'):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    node = ast.parse(literal, mode="eval").body
            except (SyntaxError, ValueError, SyntaxWarning, DeprecationWarning):
                raise ValueError("list_escape") from None
            if not isinstance(node, ast.Constant) or type(node.value) is not str:
                raise ValueError("list_syntax")
            out.append(node.value)
        else:
            out.append(_Number(literal))
        start = m.end()
        while raw[start].isspace():
            start += 1
        if raw[start] not in ",]":
            raise ValueError("list_syntax")
        if raw[start] == "]" and start != len(raw) - 1:
            raise ValueError("list_syntax")
        start += 1
    return out


def _nonfinite(_):
    raise ValueError("list_nonfinite")


def _source_items(raw: str) -> tuple[list, str]:
    if not isinstance(raw, str) or len(raw) > _MAX_RAW:
        raise ValueError("list_source_limit")
    raw = raw.strip()
    if not (raw.startswith("[") and raw.endswith("]")):
        raise ValueError("list_syntax")
    try:
        items = json.loads(raw, parse_float=_Number, parse_int=_Number, parse_constant=_nonfinite)
        parser = "json"
    except json.JSONDecodeError:
        items = _python_list(raw)
        parser = "literal"
    except RecursionError:
        raise ValueError("list_nested") from None

    if not items or len(items) > _MAX_ELEMENTS:
        raise ValueError("list_size")
    for v in items:
        if not isinstance(v, str):
            raise ValueError("list_nonatom")  # noqa: TRY004 - invalid source content, not a caller type error
        if not v.strip():
            raise ValueError("list_empty")
        if _BAD.search(v):
            raise ValueError("list_unsafe_text")
    return items, parser


def parse_list(raw: str) -> list[str]:
    """Parse a flat nonempty source list, preserving boundaries and decimals."""
    return [str(v) for v in _source_items(raw)[0]]


_COUNTS = ["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
_ENUM = re.compile(
    r"\b(?:what|which|state|give|list|identify|name|provide|report) "
    r"(?:(?:are|were) )?(?:the )?(?:first |last |top )?(" + "|".join(_COUNTS) + r"|[0-9]+)\b(?![-.%])",
    re.IGNORECASE,
)
_ASK = re.compile(r"\b(?:what|which|who|where|when|why|how(?: many| much)?)\b", re.IGNORECASE)
_JOIN = re.compile(
    r"(?:[,;?]\s*(?:and\s+)?|\s+and\s+)(?=(?:(?:by|with|at|under|in|for)\s+)?"
    r"(?:what|which|who|where|when|why|how)\b)",
    re.IGNORECASE,
)
_POSITION = re.compile(r"\b(?:respectively|in (?:that|this|the same) order)\b", re.IGNORECASE)
_ORDER = re.compile(
    r"\b(?:in (?:(?:the|their) )?(?:ranked|rank|chronological|ascending|descending|increasing|"
    r"decreasing|table|panel|figure|clone|row|column|listed|given|alphabetical) order|"
    r"in (?:the )?order(?! to\b)|ordered from|"
    r"(?:ascending|descending|chronological) sequence|(?:highest to lowest|lowest to highest|"
    r"largest to smallest|smallest to largest|earliest to latest|first to last|left to right|top to bottom)|"
    r"(?:the )?ranking of|order (?:them|from|in which)|ordered by|ranked (?:by|from)|"
    r"in (?:the )?order (?:of|shown|given|listed|presented|specified|stated|they))\b",
    re.IGNORECASE,
)
_AMBIGUOUS_ORDER = re.compile(
    r"\b(?:followed by|corresponding|paired|in sequence|sequence of|in (?:their|its) order|"
    r"first .{0,40} then|steps|stages|phases|for each|for both|each of|one per|one for|label(?:ed)? (?:each|your))\b",
    re.IGNORECASE,
)
_NUMBERED = re.compile(r"\((?:1|i|a)\).*\((?:2|ii|b)\)", re.IGNORECASE | re.DOTALL)
_SLOT_RANGE = re.compile(
    r"\b(?:tables?|fig(?:ures?)?s?\.?|panels?|rows?|columns?|sections?)\s+"
    r"(?:\d+|[a-z])\s*(?:through|to|[-–—])\s*(?:\d+|[a-z])\b",
    re.IGNORECASE,
)
_ROLES = re.compile(
    r"\b(for|using|of|in|at|under|from|among|used by|are|were|had|with|do|does|on|by)\s+(?:the\s+)?",
    re.IGNORECASE,
)
_REPORT = re.compile(
    r"\b(?:counts?|sizes?|percentages?|rates?|errors?|totals?|values?|amounts?|numbers?|scores?|"
    r"dates?|years?|means?|averages?|temperatures?|levels?|weights?|lengths?|times?|"
    r"thresholds?|proportions?|concentrations?|measurements?|frequencies|ratios?)\b",
    re.IGNORECASE,
)
_COLLECTION = re.compile(
    r"\b(?:who (?:is|are|was|were|did|contributed)|"
    r"which (?!of\b)[\w-]+(?: [\w-]+){0,4}(?:s\b| (?:are|were|do|did|have|had)\b)|"
    r"what (?:are|were) (?:the )?(?:[\w-]+ ){0,4}[\w-]+s\b|what (?:keywords|genes|terms|types|categories|"
    r"countries|names|methods|factors|features|parameters|models|datasets|items|components|sequence lengths)\b|"
    r"(?:list|name|identify) (?:all |the )?(?:[\w-]+ ){0,4}[\w-]+s\b)",
    re.IGNORECASE,
)
_MULTI_VALUE = re.compile(r"[\n;]|(?:(?<=[a-z])\.\s+|[!?]\s+)[A-Z][a-z]+\b|,\s*(?:and|or)\s+")
_LABELED = re.compile(r"^[^:\n]{1,80}(?::\s+\S|\s+[-–—]\s+\d)")
_DENSE = re.compile(r"(?:[+±≈=≤≥∈∫∑∏∉∂∇]|\\[a-z()\[\]]|(?<=\d)\s*(?:and|or)\s+[-+]?\d)", re.IGNORECASE)
_EMBEDDED_NUMBER = re.compile(
    r"(?<![\w.])\d+(?:[.,]\d+)*(?!\w)|[$€£¥]\s*\d|[<>≤≥～]\s*\d"
)


def _key(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).split()).casefold()


def _count(m: re.Match) -> int:
    word = m[1].lower()
    if word in _COUNTS:
        return _COUNTS.index(word) + 2
    return int(word) if len(word) <= 2 else 100


def _subquestions(q: str) -> list[str]:
    first = _ASK.search(q)
    if not first:
        return []
    # Ignore introductory document locations before the first request.
    return [p.strip(" ?.,") for p in _JOIN.split(q[first.start() :])]


def _roles(text: str, n: int, explicit: bool) -> list[str]:
    """Locate a contiguous enumeration, not just a word such as respectively."""
    # Never take a suffix of a longer list by splitting blindly at the last
    # comma. A complete candidate needs an introductory word and a conjunction.
    # 'the totals for Cues, Warnings, and Messages' starts at 'Cues'.
    # Do not find a new role anchor inside the second or subsequent item.
    head = re.split(r",|\s+and\s+", text, maxsplit=1, flags=re.IGNORECASE)[0]
    anchors = list(_ROLES.finditer(head))
    anchors.sort(key=lambda m: m[1].lower() not in {"for", "using"})
    for m in anchors:
        if not explicit and (m[1].lower() != "for" or not _REPORT.search(text[: m.start()])):
            continue
        tail = text[m.end() :].strip(" ,?")
        if not re.search(r"\s+and\s+", tail, re.IGNORECASE) or re.search(
            r"\b(?:or|followed by)\b|;", tail, re.IGNORECASE
        ):
            continue
        if not explicit and re.search(r"\bpages?\s+\d", tail, re.IGNORECASE):
            continue
        parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", tail, flags=re.IGNORECASE)
        if len(parts) != n:
            continue
        parts = [p.strip() for p in parts]
        if parts[-1].lower().endswith(" dates") and all(
            p.lower().split(" dates")[0] in {"received", "accepted", "submitted", "revised", "published"}
            for p in parts
        ):
            parts[-1] = parts[-1].rsplit(" ", 1)[0]
        if any(not p or len(p) > 100 or _ASK.search(p) for p in parts):
            continue
        if len({_key(p) for p in parts}) != n:
            raise ValueError("list_role_collision")
        return parts
    return []


def _relation(q: str, values: list) -> tuple[str, str, list, str, str]:
    n = len(values)
    if _NUMBERED.search(q):
        raise ValueError("list_numbered_groups")
    parts = _subquestions(q)
    request = parts[0] if parts else q
    pos = _POSITION.search(request)
    order = _ORDER.search(request)
    cardinal = _ENUM.search(q)
    if len(parts) > 1:
        if len(parts) != n or cardinal or any(_ORDER.search(p) or _POSITION.search(p) for p in parts):
            raise ValueError("list_multiple_groups")
        if len({_key(p) for p in parts}) != n or any(len(p) > 180 for p in parts):
            raise ValueError("list_role_collision")
        return "fields", "position", parts, "separate_questions", parts[0]

    if cardinal and _count(cardinal) != n:
        raise ValueError("list_cardinality")
    if pos:
        roles = _roles(request[: pos.start()], n, True)
        if not roles:
            raise ValueError("list_unclear_roles")
        return "fields", "position", roles, "explicit_roles", pos[0]
    if _POSITION.search(q):
        raise ValueError("list_unclear_roles")
    if order:
        if re.search(r"\b(?:ties?|tied|equal rank|jointly)\b", q, re.IGNORECASE):
            raise ValueError("list_ties")
        return "ordered", "position", [None] * n, "explicit_order", order[0]
    if _AMBIGUOUS_ORDER.search(request) or re.search(
        r"(?<!-)\border(?:ed)?\b(?! to\b)", q, re.IGNORECASE
    ):
        raise ValueError("list_unclear_order")

    roles = _roles(request, n, False)
    if roles:
        return "fields", "position", roles, "enumerated_roles", roles[0]
    collection = cardinal or _COLLECTION.search(request)
    if (
        not collection
        or _SLOT_RANGE.search(q)
        or re.search(r"\b(?:and|versus|vs|both)\b|;", request, re.IGNORECASE)
    ):
        raise ValueError("list_unclear_relation")
    if len({_key(v) for v in values}) < n:
        raise ValueError("list_duplicate_entity")
    return "unordered", "none", [None] * n, "common_predicate", collection[0]


def _scalar(raw: str, q: str, numeric: bool) -> None:
    if len(_subquestions(q)) > 1 or _POSITION.search(q):
        raise ValueError("scalar_multiple_requests")
    if numeric:
        return
    if _NUMBERED.search(q) or re.search(r"\b(?:what|which)\b[^?]{0,70},\s*and\b", q, re.IGNORECASE):
        raise ValueError("scalar_multiple_requests")
    if _ENUM.search(q) or _MULTI_VALUE.search(raw) or re.search(r"\b(?:and|or)\b", raw, re.IGNORECASE):
        raise ValueError("string_multiple_values")
    if (raw.startswith(("[", "{")) and not re.fullmatch(r"\[[0-9]+\]", raw)) or _LABELED.match(raw):
        raise ValueError("string_structured")


def build_reference(row: dict, *, audit: dict | None = None) -> dict:
    """Build a reference or flag a review candidate. Does not verify page images."""
    if not isinstance(row, dict) or type(row.get("answerable")) is not bool:
        raise ValueError("answerable_flag")
    qid, q, raw = (row.get(k) for k in ("id", "question", "answer"))
    if any(not isinstance(v, str) or not v.strip() or _BAD.search(v) for v in (qid, q, raw)):
        raise ValueError("source_text")
    fmt = row.get("answer_format")
    u = (row.get("kind") == "unanswerable", fmt == "Unanswerable", raw == "Not answerable.")
    parser = "scalar"
    if not row["answerable"]:
        related = row.get("related_context_pages")
        if (
            not all(u)
            or row.get("evidence_pages") != []
            or not isinstance(related, list)
            or not related
            or any(type(p) is not int or p < 0 for p in related)
            or len(set(related)) != len(related)
        ):
            raise ValueError("unanswerable_source")
        shape, relation, binding = "none", "unanswerable", "none"
        items, rule, trigger = [], "native_u", raw
    elif any(u):
        raise ValueError("inconsistent_status")
    elif fmt == "List":
        values, parser = _source_items(raw)
        if not 2 <= len(values) <= 8:
            raise ValueError("list_length")
        if any(_MULTI_VALUE.search(v) or _LABELED.match(v) for v in values):
            raise ValueError("list_compound_values")
        shape = "array"
        relation, binding, roles, rule, trigger = _relation(q, values)
        # For independent subquestions infer units from the relevant request.
        # e.g. "what percentage ..., and how many ...?" has two target units.
        items = [
            infer_atom(
                str(v),
                role if rule == "separate_questions" else q,
                numeric=isinstance(v, _Number),
                role=role,
            )
            for v, role in zip(values, roles)
        ]
        if any(item["type"] == "text" and _DENSE.search(item["display"]) for item in items):
            raise ValueError("list_complex_text")
        if relation == "unordered":
            kinds = {v["type"] for v in items}
            if "quantity" in kinds and (
                len(kinds) > 1
                or re.search(r"\b(?:IDs|identifiers|genotypes|chromosomes)\b", q, re.IGNORECASE)
            ):
                raise ValueError("list_ambiguous_quantity")
            seen = set()
            for item in items:
                words = {_key(v) for v in (item["display"], *item["aliases"])}
                if words & seen:
                    raise ValueError("list_alias_collision")
                seen.update(words)
            for i, item in enumerate(items):
                if item["type"] != "text" and any(
                    i != j and match_atom(item, other["display"]) is True
                    for j, other in enumerate(items)
                ):
                    raise ValueError("list_duplicate_entity")
    elif fmt in ("Integer", "Float", "String"):
        numeric = fmt != "String"
        _scalar(raw, q, numeric)
        shape, relation, binding = "scalar", "single", "none"
        items = [infer_atom(raw, q, numeric=numeric)]
        if items[0]["type"] == "text" and _DENSE.search(raw):
            raise ValueError("string_complex_text")
        if (
            items[0]["type"] == "text"
            and "," in raw
            and (
                raw.count(",") >= 2
                or _COLLECTION.search(q)
                or re.search(r"\b(?:keywords?|subject areas|terms|authors|topics)\b", q, re.IGNORECASE)
            )
        ):
            raise ValueError("string_possible_list")
        rule, trigger = "single_value", raw
    else:
        raise ValueError("answer_format")

    # An unparsed count, amount or date inside a sentence could otherwise bypass
    # the typed comparator. Keep these for review instead of asking a text judge.
    if any(item["type"] == "text" and _EMBEDDED_NUMBER.search(item["display"]) for item in items):
        raise ValueError("embedded_number_in_text")

    if audit is not None:
        source = "answer" if shape != "array" else "question"
        offset = (raw if source == "answer" else q).index(trigger)
        audit.update(
            parser=parser,
            rule_id=rule,
            trigger=trigger,
            source=source,
            span=[offset, offset + len(trigger)],
            types=[v["type"] for v in items],
        )
    return {
        "schema": "mmprolong.reference.v3",
        "qid": qid,
        "question": q,
        "answerable": row["answerable"],
        "shape": shape,
        "relation": relation,
        "binding": binding,
        "items": items,
    }
