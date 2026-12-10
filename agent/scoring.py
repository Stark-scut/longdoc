"""Offline short-answer extraction and attributed official benchmark metrics."""
import ast
import contextlib
import io
import json
from pathlib import Path
import re
from .client import completed
from .metrics.mmlongbench import eval_score, eval_acc_and_f1

EXTRACT_PROMPT = (Path(__file__).parent / "prompts/extract.txt").read_text()
RAW_PROTOCOL_ROUTE = "reasoner_protocol_raw"

def has_answer(result):
    return result.get("execution_status") == "completed" and bool(result.get("raw_answer"))

def score(result, case, client):
    result["score"] = 0.0
    v2 = client.config.get("reasoner_v2", False)
    reasoner_reply = result.get("last_reasoner_result") or {}
    failure = result.get("reasoner_protocol_failure") if v2 else None
    if failure and result.get("stop_reason") == "reasoner_protocol_error":
        raw = failure["raw_generation"]
        if failure["route"] == "plain_text":
            result["scoring_route"] = "reasoner_plain_text"
            raw = raw.strip()
        else:
            result["scoring_route"] = RAW_PROTOCOL_ROUTE
    elif has_answer(result):
        raw = result["raw_answer"]
        if v2:
            analysis = reasoner_reply.get("analysis")
            if isinstance(analysis, str) and analysis.strip():
                raw = analysis.rstrip() + "\n\n" + raw
                result["scoring_route"] = "reasoner_analysis_answer"
            else:
                result["scoring_route"] = "reasoner_answer_only"
    else:
        result["scoring_status"] = "not_answered"
        return
    if v2:
        payload = "\n\nQuestion:{}\nAnalysis:{}\n".format(case["question"], raw)
        response = client.complete("extractor", [{"role": "user", "content": EXTRACT_PROMPT},
                                                 {"role": "assistant", "content": payload}],
                                   allow_truncated=True)
        text = completed(response, allow_truncated=True)["message"].get("content") or ""
    else:
        text = extract_answer(case["question"], raw, client, EXTRACT_PROMPT)
    score_extraction(result, case, text, client.audit, require_answer_format=v2)

def extract_answer(question, raw_answer, client, prompt):
    # Ground truth, gold page IDs and answer format are never placed in this request.
    payload = json.dumps({"question": question, "model_response": raw_answer}, ensure_ascii=False)
    response = client.complete("extractor", [
        {"role": "system", "content": prompt},
        {"role": "user", "content": "Extract from the following data:\n" + payload}])
    return completed(response)["message"].get("content") or ""

def score_extraction(result, case, text, audit, *, require_answer_format=False):
    result["extracted_res"] = text
    if require_answer_format:
        match = re.search(r"Extracted answer:\s*(.*?)\s*Answer format:", text, re.S)
    else:
        match = re.search(r"Extracted answer:\s*(.*?)(?:\n\s*Answer format:|\Z)", text, re.S | re.I)
    if not match or not match.group(1).strip():
        raise ValueError("Extractor response lacks Extracted answer / Answer format"
                         if require_answer_format else "Extractor response lacks Extracted answer")
    pred = match.group(1).strip()
    gt = case["answer"]
    answer_format = case["answer_format"]
    if answer_format == "List":
        # The official code uses eval on string lists. Parse them safely first.
        if isinstance(gt, str) and gt.strip().startswith("["):
            gt = ast.literal_eval(gt)
        if isinstance(pred, str) and pred.strip().startswith("["):
            pred = ast.literal_eval(pred)
    with contextlib.redirect_stdout(io.StringIO()):
        value = eval_score(gt, pred, answer_format)
    result.update(pred=pred, score=value, answer_correct=value == 1.0, scoring_status="scored")
    audit.emit("offline_score", score=value, pred=pred)

def metrics(rows):
    if not rows:
        return 0.0, 0.0
    values = [dict(answer=r.get("answer", ""), pred=r.get("pred", "Fail to answer"),
                   score=r.get("score", 0.0)) for r in rows]
    with contextlib.redirect_stdout(io.StringIO()):
        return eval_acc_and_f1(values)
