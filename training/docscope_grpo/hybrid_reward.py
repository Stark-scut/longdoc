"""Conservative v5c reward. Only answer text (never analysis) reaches the judge."""

import fcntl
import json
import os
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import httpx

from agent.logging import atomic, fingerprint, read

from .dev_judge import PROMPT, SCHEMA, parse
from .reward import number, unique

TEMPLATE = PROMPT.read_text()
MODEL = "docscope-judge"
COUNT = re.compile(r"\b(how many|number of|count of|what year|which year)\b", re.IGNORECASE)


def clean(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def valid_string(v):
    return isinstance(v, str) and bool(v.strip()) and "<|" not in v and not re.search(r"[\ud800-\udfff]", v)


def decode(text):
    if not isinstance(text, str):
        return None
    text = text.removeprefix("<think>\n\n</think>\n\n")
    try:
        obj = json.loads(text, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return None
    if not isinstance(obj, dict) or not valid_string(obj.get("analysis")):
        return None
    status = obj.get("status")
    if status not in ("answerable", "insufficient"):
        return None
    key = "answer" if status == "answerable" else "missing"
    if list(obj) != ["analysis", "status", key]:
        return None
    v = obj[key]
    if key == "answer" and valid_string(v):
        return obj
    if isinstance(v, list) and v and all(map(valid_string, v)):
        return obj
    return None


def fraction(s):
    if re.fullmatch(r"[+-]?\d{1,15}\s*/\s*[1-9]\d{0,14}", s):
        return Fraction(s.replace(" ", ""))


def rule(question, gold, pred):
    """Return (score or None for semantic review, route). No substring matching."""
    g, a = clean(gold), clean(pred)
    if a == g:
        return 1.0, "exact"
    yesno = {"true": True, "yes": True, "false": False, "no": False}
    if g.lower() in yesno and a.lower() in yesno:
        return float(yesno[g.lower()] == yesno[a.lower()]), "boolean"
    # No generic relative tolerance, digit extraction, or silent percent conversion.
    ng, na = number(g), number(a)
    if ng and na:
        if ng == na:
            return 1.0, "number"
        integer_target = not ng[1] and not na[1] and ng[0] == ng[0].to_integral_value()
        integer_answer = na[0] == na[0].to_integral_value()
        rounded = re.search(r"approx|round|nearest", question, re.IGNORECASE)
        if integer_target and (COUNT.search(question) or (integer_answer and not rounded)):
            return 0.0, "integer_mismatch"
    if g[:1] in "$£€" and a[:1] == g[:1] and number(g[1:]) and number(g[1:]) == number(a[1:]):
        return 1.0, "currency"
    if "/" in g or "/" in a:
        fg = Fraction(ng[0]) if ng and not ng[1] else fraction(g)
        fa = Fraction(na[0]) if na and not na[1] else fraction(a)
        if fg is not None and fg == fa and not re.search(r"date|month|year|ratio", question, re.IGNORECASE):
            return 1.0, "fraction"
    # Ambiguous rounding, units, dates, lists, names and descriptions require context.
    return None, "judge"


def classify(text, ref):
    obj = decode(text)
    if obj is None:
        return -0.1, "format", None
    if obj["status"] == "insufficient":
        return float(not ref["is_answerable"]), "insufficient", None
    if not ref["is_answerable"]:
        return 0.0, "false_answer", None
    answer = obj["answer"]
    if isinstance(answer, list):
        answer = json.dumps(answer, ensure_ascii=False)
    score, route = rule(ref["question"], ref["gold_answer"], answer)
    if score is not None:
        return score, route, None
    prompt = TEMPLATE.format(question=ref["question"], gold_answer=ref["gold_answer"], model_answer=answer)
    return None, route, (fingerprint([ref["qid"], prompt]), prompt)


def request(client, url, prompt, limit):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "seed": 42,
        "max_tokens": limit,
        "chat_template_kwargs": {"enable_thinking": False},
        "structured_outputs": {"json": SCHEMA},
    }
    result = client.post(url + "/chat/completions", json=payload)
    result.raise_for_status()
    choice = result.json()["choices"][0]
    raw = choice["message"]["content"]
    decision = parse(raw) if choice["finish_reason"] == "stop" else None
    return {"raw": raw, "decision": decision, "finish_reason": choice["finish_reason"], "max_tokens": limit}


def remote_request(client, url, prompt, limit):
    """Give a dropped SSH tunnel time to recover before giving up on a live step."""
    for delay in (0, 5, 15, 30):
        if delay:
            time.sleep(delay)
        try:
            return request(client, url, prompt, limit)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code < 500 or delay == 30:
                raise
        except httpx.TransportError:
            if delay == 30:
                raise
        print(f"Judge unavailable at {url}, retrying", flush=True)


def judge(client, url, cache, key, prompt):
    # Serialize identical answers across ranks and both training jobs.
    dest = cache / f"{key}.json"
    with (cache / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists():
            rec = read(dest)
            if rec["key"] != key or not rec["decision"] or parse(rec["raw"]) != rec["decision"]:
                raise ValueError(f"Invalid cached decision {dest}")
            return float(rec["decision"]["consistent"]), "cached"
        remote = os.getenv("DOCSCOPE_REMOTE_JUDGE") == "1"
        for limit in (512, 2048):
            try:
                rec = (remote_request if remote else request)(client, url, prompt, limit)
            except (httpx.HTTPError, KeyError, ValueError, IndexError, TypeError) as e:
                rec = {"error": str(e)[:500], "decision": None}
                if remote and isinstance(e, (httpx.TransportError, httpx.HTTPStatusError)) and (
                    isinstance(e, httpx.TransportError) or e.response.status_code >= 500
                ):
                    atomic(cache / "failures" / f"{key}_{limit}.json", rec)
                    return None, "judge_unreachable"
            if rec["decision"] is not None:
                atomic(dest, dict(rec, key=key))
                return float(rec["decision"]["consistent"]), "online"
            atomic(cache / "failures" / f"{key}_{limit}.json", dict(rec, key=key))
        return None, "judge_failed"


def batch(completions, solutions, url, cache, client):
    results, tasks = [], {}
    for text, solution in zip(completions, solutions, strict=True):
        ref = json.loads(solution)
        score, route, task = classify(text, ref)
        entry = {"qid": ref["qid"], "score": score, "route": route}
        if task:
            key, prompt = task
            tasks[key] = prompt
            entry["key"] = key
        results.append(entry)
    if tasks:
        with ThreadPoolExecutor(max_workers=min(16, len(tasks))) as pool:
            pending = {k: pool.submit(judge, client, url, cache, k, p) for k, p in tasks.items()}
            for r in results:
                if "key" in r:
                    r["score"], r["route"] = pending[r["key"]].result()
    return results


def rewards(completions, solutions, trainer_state):
    import torch.distributed as dist

    start = time.monotonic()
    folder = Path(os.environ["DOCSCOPE_REPORT"])
    cache = Path(os.environ["DOCSCOPE_CACHE"])
    url = os.environ["DOCSCOPE_JUDGE"]
    with httpx.Client(trust_env=False, timeout=120) as client:
        local = batch(completions, solutions, url, cache, client)
    rank = dist.get_rank() if dist.is_initialized() else 0
    parts = [local]
    if dist.is_initialized():
        parts = [None] * dist.get_world_size()
        dist.all_gather_object(parts, local)
    rows = [r for part in parts for r in part]
    failed = {r["qid"] for r in rows if r["score"] is None}
    # A missing decision cannot be treated as a negative training signal.
    if rank == 0:
        elapsed = time.monotonic() - start
        with (folder / "rewards.jsonl").open("a") as log:
            print(
                json.dumps(
                    {
                        "step": trainer_state.global_step,
                        "seconds": elapsed,
                        "quarantined": sorted(failed),
                        "rows": rows,
                    }
                ),
                file=log,
            )
        if failed:
            print(f"Zeroing all four rewards for {len(failed)} groups with missing judgments", flush=True)
    if any(r["route"] == "judge_unreachable" for r in rows):
        raise RuntimeError("Remote Judge unreachable after retries. Check the SSH tunnel and Judge logs.")
    if failed and all(r["qid"] in failed for r in rows):
        raise RuntimeError("No usable group after Judge retries. Check judge.log.")
    return [0.0 if r["qid"] in failed else r["score"] for r in local]
