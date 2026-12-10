"""Shared recovery of Reasoner replies before short-answer extraction."""

import json
import re

import json_repair

from .client import Failure
from .reasoner import validate_result


ROUTES = ("strict_json", "json_array", "trailing_json", "json_repair", "plain_text", "unrecovered")
JSON_START = re.compile(r'\{\s*"(?:analysis|status|response|answer|missing)"\s*:')


def repaired_json(text):
    try:
        return json_repair.loads(text)
    except (ValueError, RecursionError):
        return None


def missing_status_with_response(text):
    value = repaired_json(text)
    if not isinstance(value, dict) or "status" in value:
        return False
    response = value.get("response")
    return ((isinstance(response, str) and bool(response.strip()))
            or (isinstance(response, list) and all(isinstance(item, str) for item in response)))


def normalized(value, answer_field, *, allow_string_missing=False):
    if not isinstance(value, dict):
        return None
    answer = value.get(answer_field)
    if isinstance(answer, list) and all(isinstance(item, str) for item in answer):
        answer = json.dumps(answer, ensure_ascii=False)
    validation_reply = {**value, "answer": answer}
    if allow_string_missing and value.get("status") == "insufficient":
        missing = value.get("missing")
        if isinstance(missing, list) and all(isinstance(item, str) and item.strip() for item in missing):
            validation_reply["missing"] = [{"missing_claim": item} for item in missing]
    try:
        validate_result(validation_reply)
    except Failure:
        return None
    return {**value, answer_field: answer}


def recover(raw, answer_field="response", *, allow_string_missing=False):
    text = raw.strip()
    candidate = text
    if text.startswith("```"):
        candidate = text.partition("\n")[2].removesuffix("```").strip()
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        parsed = None
    reply = normalized(parsed, answer_field, allow_string_missing=allow_string_missing)
    if reply is not None:
        route = "json_array" if isinstance(parsed.get(answer_field), list) else "strict_json"
        return route, reply

    matches = []
    decoder = json.JSONDecoder()
    for match in JSON_START.finditer(text):
        try:
            value, end = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        reply = normalized(value, answer_field, allow_string_missing=allow_string_missing)
        if reply is not None:
            matches.append((reply, end))
    if len(matches) > 1:
        return "unrecovered", None
    if matches and text[matches[0][1]:].strip() in ("", "```"):
        return "trailing_json", matches[0][0]

    reply = normalized(repaired_json(text), answer_field, allow_string_missing=allow_string_missing)
    if reply is not None:
        return "json_repair", reply
    if text and not text.startswith(("{", "[", "```")) and not JSON_START.search(text):
        # Offline only. Preserve prose without inferring a Reasoner status.
        return "plain_text", {answer_field: text}
    return "unrecovered", None
