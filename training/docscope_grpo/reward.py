"""Conservative direct reward for answerable DocScope numeric questions."""
from decimal import Decimal
import json
import re
import unicodedata


def number(value):
    if not isinstance(value, str) or len(value) > 80:
        return None
    text = unicodedata.normalize("NFKC", value).strip().replace("−", "-")
    if not re.fullmatch(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?\s*%?", text):
        return None
    return Decimal(text.rstrip("%").strip().replace(",", "")), text.endswith("%")


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate field")
    return obj


def swift_reward(text, solution):
    # Swift includes Qwen3.5's non-thinking assistant prefix in the completion.
    # Strip just one literal template prefix. Keep generated prose and reasoning.
    if isinstance(text, str):
        text = text.removeprefix("<think>\n\n</think>\n\n")
    return reward(text, solution)


def reward(text, solution):
    target = number(solution)
    if target is None:
        raise ValueError("This pilot requires a numeric reference")
    return score_response(text, lambda value: number(value) == target)


def score_response(text, correct):
    try:
        obj = json.loads(text, object_pairs_hook=unique)
    except (ValueError, TypeError, RecursionError):
        return -0.1
    if not isinstance(obj, dict) or not isinstance(obj.get("analysis"), str) or not obj["analysis"].strip():
        return -0.1
    status = obj.get("status")
    key = "answer" if status == "answerable" else "missing"
    if list(obj) != ["analysis", "status", key]:
        return -0.1
    value = obj[key]
    if status == "insufficient":
        valid = isinstance(value, list) and value and all(isinstance(t, str) and t.strip() for t in value)
        return 0.0 if valid else -0.1
    if status != "answerable" or not isinstance(value, str) or not value.strip():
        return -0.1
    return float(correct(value))
