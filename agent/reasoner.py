"""Reasoner accepts only explicit, versioned evidence and no ground truth."""
from pathlib import Path
from .client import Failure, completed

PROMPT = (Path(__file__).parent / "prompts/reasoner.txt").read_text()
V2_PROMPT = Path(__file__).parent / "prompts/reasoner_v2.txt"
V5C_PROMPT = V2_PROMPT.with_name("reasoner_v5c.txt")


class ReasonerProtocolFailure(Failure):
    def __init__(self, raw, route):
        super().__init__("reasoner_protocol_error", "Could not recover a structured Reasoner result")
        self.raw = raw
        self.route = route


def reason(question, evidence, client, *, v2=False):
    snapshot = evidence.snapshot()
    if not snapshot.pages:
        raise Failure("empty_evidence", "Store relevant read pages in evidence memory before calling Reasoner", True)
    result = reason_from_parts(question, evidence.render(snapshot), client, v2=v2)
    return {**result, "evidence_version": snapshot.version, "_input_pages": list(snapshot.pages)}


def reason_from_parts(question, evidence_parts, client, *, v2=False):
    parts = [{"type": "text", "text": "Question: " + question}, *evidence_parts]
    prompt = V5C_PROMPT if v2 and client.config.get("reasoner_v5c") else V2_PROMPT
    messages = [{"role": "system", "content": prompt.read_text() if v2 else PROMPT},
                {"role": "user", "content": parts}]
    result = reason_v2(client, messages) if v2 else client.json("reasoner", messages)
    validate_result(result)
    return result


def reason_v2(client, messages):
    from .reasoner_json_recovery import recover

    response = client.complete("reasoner", messages, allow_truncated=True)
    choice = completed(response, allow_truncated=True)
    raw = choice["message"].get("content")
    if not isinstance(raw, str) or not raw.strip():
        completed(response)  # Retain output_truncated when the response has no usable text.
        raise Failure("empty_reasoner_response", "Reasoner produced no answer text")
    route, result = recover(raw, answer_field="answer", allow_string_missing=True)
    client.audit.emit("reasoner_recovery", route=route, finish_reason=choice["finish_reason"])
    if result is None or route == "plain_text":
        raise ReasonerProtocolFailure(raw, route)
    if result["status"] == "insufficient":
        missing = [item if isinstance(item, dict) else {"missing_claim": item} for item in result["missing"]]
        return {"status": "insufficient", "missing": missing}
    return result


def validate_result(result):
    status = result.get("status")
    if status == "answerable":
        if not isinstance(result.get("answer"), str) or not result["answer"].strip():
            raise Failure("invalid_reasoner_answer", "answerable requires a nonempty string answer")
    elif status == "insufficient":
        missing = result.get("missing")
        if not isinstance(missing, list) or not missing or not all(isinstance(v, dict) for v in missing):
            raise Failure("invalid_reasoner_missing", "insufficient requires a nonempty missing list")
    else:
        raise Failure("invalid_reasoner_status", str(status))
