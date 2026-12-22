"""Experiment B. Rejudge frozen 838-question v5c outputs using MMLongBench v1.1 prompts."""
import argparse
import ast
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import re
from statistics import mean
import time

import httpx

from agent.logging import atomic, fingerprint, read, sha


ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "output/mmlongbench"
PROMPTS = ROOT.parent / "papers/MMLongBench/utils_prompt.py"
DEFAULT_OUT = BENCH / "judge_v11_qwen35_9b_838"
SOURCES = {
    "Base": "qwen35_gold_ocr_crops_agent_reasoner_v5c_extract_v3",
    "LoRA-211": "docscope_grpo_211_v5c_extract_v3/lora",
    "Full-211": "docscope_grpo_211_v5c_extract_v3/full",
    "Full-211-R2": "docscope_grpo_full211_r2_seed2026_v5c_extract_v3/full",
    "P2": "docscope_grpo_p2_full_llm211_v5c_extract_v3/full",
    "P3": "docscope_grpo_p3_llm_aligner211_v5c_extract_v3/full",
    "P4": "docscope_grpo_p4_full_t1_211_v5c_extract_v3/full",
    "Hybrid-LoRA-94": "docscope_grpo_hybrid_lora94_v5c_extract_v3/lora",
    "Hybrid-Full-94": "docscope_grpo_hybrid_full94_v5c_extract_v3/full",
    "LoRA-598": "docscope_grpo_598_lora296_v5c_extract_v3/lora",
    "Full-598": "docscope_grpo_598_full296_v5c_extract_v3/full",
}
SMOKE_IDS = {0, 3, 6, 7, 14, 17, 37, 73, 159, 238, 682, 699, 714, 952, 964, 1057}
MATCH = ("doc_id", "question", "answer", "answer_format", "evidence_pages",
         "input_page_indices", "generation_input")
GENERATION = dict(temperature=0, seed=42, max_tokens=1024, stream=False,
                  chat_template_kwargs={"enable_thinking": False})


def prompts(path):
    """Read only prompt constants. No imports of upstream GPU or ROUGE dependencies."""
    names = {"DOC_QA_JUDGE_PROMPT", "DOC_QA_LIST_F1_JUDGE_PROMPT",
             "CURRENT_CASE_PROMPT", "CURRENT_LIST_CASE_PROMPT"}
    values = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in names:
                values[name] = ast.literal_eval(node.value)
    return {
        False: (values["DOC_QA_JUDGE_PROMPT"], values["CURRENT_CASE_PROMPT"]),
        True: (values["DOC_QA_LIST_F1_JUDGE_PROMPT"], values["CURRENT_LIST_CASE_PROMPT"]),
    }


def reference(row):
    """Keep the original type labels. Only adapt reference serialization for the judge."""
    gt = row["answer"]
    if row["answer_format"] != "List":
        return str(gt), None, "scalar"
    if isinstance(gt, str):
        try:
            gt = json.loads(gt)
        except json.JSONDecodeError:
            gt = ast.literal_eval(gt)
    kind = "array"
    if not isinstance(gt, list):
        if type(gt) not in (int, float):
            raise ValueError(f"Unexpected List reference {gt!r}")
        gt, kind = [gt], "scalar_as_one_item"
    return json.dumps(gt, ensure_ascii=False, allow_nan=False), len(gt), kind


def candidate(row):
    outcome = row["reasoner_outcome"]
    if outcome == "answerable":
        # P4 #952 had an extractor error, but its Reasoner answer is available.
        value = row["last_reasoner_result"]["answer"]
        if isinstance(value, list):
            value = json.dumps(value, ensure_ascii=False)
    elif outcome == "protocol_fallback":
        value = row["reasoner_protocol_failure"]["raw_generation"]
    elif outcome in {"insufficient", "error"}:
        return None
    else:
        raise ValueError(f"Unknown Reasoner outcome {outcome}")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing answer for #{row['benchmark_sample_index']}")
    return value


def append_case(cases, requests, r, name, idx, templates, model):
    append_prediction(cases, requests, r, name, idx, templates, model,
                      candidate(r), r["reasoner_outcome"])


def append_prediction(cases, requests, r, name, idx, templates, model, pred, route):
    """Build the same judge request for any source with a pre-extraction answer."""
    gt, size, kind = reference(r)
    key = None
    if size == 0:
        # v1.1 returns 0 when covered_count is 0. No element can match an empty key.
        route = "empty_reference"
    elif pred is not None:
        prefix, template = templates[size is not None]
        text = prefix + template.format(question=r["question"], reference=gt, prediction=pred)
        body = dict(model=model, messages=[dict(role="user", content=text)], **GENERATION)
        key = fingerprint(body)
        requests.setdefault(key, (body, size))
    cases.append(dict(run=name, id=idx, doc=r["doc_id"], question=r["question"],
                      fmt=r["answer_format"], gt=gt, reference_kind=kind, gold_count=size,
                      candidate=pred, route=route, request_id=key, source_status=r["status"],
                      old_score=float(r.get("score", 0)) if r["status"] == "complete" else 0.0))


def make_cases(names, smoke, templates, model):
    cases, requests, hashes = [], {}, {}
    base = {}
    for name in dict.fromkeys(["Base", *names]):
        path = BENCH / SOURCES[name] / "merged.json"
        hashes[name] = sha(path)
        data = read(path)
        by_id = {x["benchmark_sample_index"]: x for x in data}
        if name == "Base":
            base = by_id
            if Counter(r["answer_format"] for r in data) != dict(Int=289, Float=159, Str=241, List=149):
                raise ValueError("Unexpected base cohort")
        if len(data) != 838 or len(by_id) != 838 or by_id.keys() != base.keys():
            raise ValueError(f"Expected 838 distinct matching questions in {path}")
        if name not in names:
            continue
        for idx in sorted(by_id):
            r = by_id[idx]
            if any(r[k] != base[idx][k] for k in MATCH):
                raise ValueError(f"Question, gold or evidence mismatch at {name} #{idx}")
            if smoke and idx not in SMOKE_IDS:
                continue
            append_case(cases, requests, r, name, idx, templates, model)
    return cases, requests, hashes


def parse_verdict(text, size):
    """v1.1 fields, with strict validation so broken judge replies cannot silently become 0."""
    if not isinstance(text, str):
        raise ValueError("No judge text")
    fields = ["answer_score"] if size is None else ["student_answer_count", "covered_count"]
    data = {}
    block = text.rsplit("[JSON]:", 1)[-1]
    for m in re.finditer(r"\{", block):
        try:
            obj, _ = json.JSONDecoder().raw_decode(block[m.start():])
        except ValueError:
            continue
        if isinstance(obj, dict) and all(k in obj for k in fields):
            data = obj
    for field in fields:
        if field not in data:
            hits = re.findall(r'"' + field + r'"\s*:\s*(-?\d+(?:\.\d+)?)', block)
            if hits:
                data[field] = float(hits[-1])
    if size is None:
        score = re.search(r"\[Score\]:\s*(\d+)\s*points?", text)
        values = ([int(score[1])] if score else []) + ([data["answer_score"]] if data else [])
        if not values or any(type(x) not in (int, float) or x not in (0, 1)
                             or x != values[0] for x in values):
            raise ValueError("Missing, invalid or conflicting binary score")
        return dict(score=float(values[0]))
    counts = [data.get(k) for k in fields]
    if not all(type(n) in (int, float) and n >= 0 and int(n) == n for n in counts):
        raise ValueError("Missing or invalid list counts")
    predicted, covered = map(int, counts)
    if covered and (not predicted or size <= 0):
        raise ValueError("Positive coverage with a zero denominator")
    # Upstream utils.py:486-489 caps the final F1, not the two judge counts.
    # A single phrase can contain several gold items. Preserve outliers for review.
    return dict(score=min(1.0, 2 * covered / (predicted + size)) if covered else 0.0,
                student_answer_count=predicted, covered_count=covered)


def recover_coverage_error(cache, key, size):
    """Reparse completed responses rejected by the previous coverage check only."""
    source = cache.parent / "errors" / (key + ".json")
    if size is None or not source.exists():
        return False
    record = read(source)
    if record.get("request_id") != key or record.get("error") != "Impossible list coverage":
        return False
    last = record["attempts"][-1]
    if last.get("finish_reason") != "stop" or last.get("error") != record["error"]:
        return False
    try:
        fields = parse_verdict(last["raw"], size)
    except (ValueError, TypeError, KeyError, OverflowError):
        return False
    record["previous_error"] = record.pop("error")
    atomic(cache / source.name, dict(record, **fields))
    archive = cache.parent / "recovered_errors"
    archive.mkdir(exist_ok=True)
    source.rename(archive / source.name)
    return True


def score_one(client, url, body, size):
    attempts = []
    for attempt in range(3):
        if attempt:
            time.sleep(2 ** attempt)
        record = {}
        attempts.append(record)
        try:
            response = client.post(url + "/chat/completions", json=body)
            if response.is_error:
                record["detail"] = response.text[:600]
            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]
            record.update(raw=choice["message"]["content"], finish_reason=choice["finish_reason"],
                          usage=data.get("usage"))
            if record["finish_reason"] != "stop":
                raise ValueError(f"Unexpected finish_reason {record['finish_reason']}")
            return dict(attempts=attempts, **parse_verdict(record["raw"], size))
        except (ValueError, KeyError, IndexError, TypeError, OverflowError, httpx.HTTPError) as exc:
            record["error"] = str(exc)
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (400, 401, 403, 404):
                break
    return dict(attempts=attempts, error=attempts[-1]["error"])


def serve_requests(args, requests, cache, done):
    pending = [key for key in requests if key not in done]
    if not pending:
        return
    url = args.base_url.rstrip("/")
    headers = {"Authorization": "Bearer " + os.environ.get("JUDGE_API_KEY", "EMPTY")}
    with httpx.Client(trust_env=False, timeout=300, headers=headers) as client:
        try:
            r = client.get(url + "/models", timeout=10)
            r.raise_for_status()
            model = next((m for m in r.json()["data"] if m["id"] == args.model), None)
        except httpx.HTTPError as exc:
            raise SystemExit(f"Judge unavailable at {url}. Check tmux and SSH tunnel. {exc}") from exc
        if not model or int(model.get("max_model_len") or 16384) < 11000:
            raise SystemExit(f"Expected {args.model} with 16K context at {url}. Check /models.")
        print(f"Starting {len(pending)} requests on {url}, concurrency={args.concurrency}", flush=True)
        error_dir = cache.parent / "errors"
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            # Limit queued work so an interrupted server cannot create thousands of timeouts.
            batch = 4 * args.concurrency
            for start in range(0, len(pending), batch):
                jobs = {pool.submit(score_one, client, url, *requests[k]): k
                        for k in pending[start:start + batch]}
                failures = 0
                for future in as_completed(jobs):
                    key = jobs[future]
                    verdict = future.result()
                    verdict["request_id"] = key
                    if "error" in verdict:
                        failures += 1
                        atomic(error_dir / (key + ".json"), verdict)
                        print(f"Judge failure {key[:12]}: {verdict['error']}", flush=True)
                    else:
                        atomic(cache / (key + ".json"), verdict)
                        (error_dir / (key + ".json")).unlink(missing_ok=True)
                        done[key] = verdict
                print(f"{time.strftime('%T')} judged {len(done)}/{len(requests)} "
                      f"batch failures={failures}", flush=True)
                if failures == len(jobs):
                    break


def write_csv(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(path)


def report(folder, cases, done, *, title=None):
    rows, by_run = [], defaultdict(list)
    for case in cases:
        key = case["request_id"]
        verdict = done[key] if key else {"score": 0.0}
        coverage_warning = ("covered_count" in verdict and
                            verdict["covered_count"] > min(case["gold_count"], verdict["student_answer_count"]))
        row = dict(case, score=verdict["score"], covered_count=verdict.get("covered_count"),
                   student_answer_count=verdict.get("student_answer_count"), coverage_warning=coverage_warning)
        rows.append(row)
        by_run[case["run"]].append(row)
    summary = []
    for name, group in by_run.items():
        old = 100 * mean(x["old_score"] for x in group)
        new = 100 * mean(x["score"] for x in group)
        item = dict(run=name, n=len(group), old_acc=round(old, 3), judge_mean=round(new, 3),
                    change_of_metric=round(new-old, 3))
        for fmt in ("Int", "Float", "Str", "List"):
            subset = [x for x in group if x["fmt"] == fmt]
            item["judge_" + fmt] = round(100 * mean(x["score"] for x in subset), 3)
            if fmt == "List":
                item["list_full_credit"] = sum(x["score"] == 1 for x in subset)
                item["old_list_acc"] = round(100 * mean(x["old_score"] for x in subset), 3)
        item.update(full_credit=sum(x["score"] == 1 for x in group),
                    coverage_warnings=sum(x["coverage_warning"] for x in group),
                    unanswered=sum(x["route"] == "insufficient" for x in group),
                    source_errors=sum(x["source_status"] == "error" for x in group),
                    fallback=sum(x["route"] == "protocol_fallback" for x in group))
        summary.append(item)
    write_csv(folder / "per_question.csv", rows)
    write_csv(folder / "summary.csv", summary)
    flagged = [x for x in rows if x["coverage_warning"]]
    note = ""
    if flagged:
        write_csv(folder / "list_count_warnings.csv", flagged)
        note = (f"\n有 {len({x['request_id'] for x in flagged})} 个列表评分请求出现覆盖计数异常，"
                f"涉及 {len({x['id'] for x in flagged})} 道题、{len(flagged)} 条实验记录。"
                "按 v1.1 对最终元素 F1 封顶为 1，详见 [复核明细](list_count_warnings.csv)。\n")
    lines = ["| 模型 | 题数 | 原 ACC % | Judge 均分 % | 数值题 Int | 数值题 Float | Str | List 元素 F1 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for item in summary:
        lines.append("| {run} | {n} | {old_acc:.2f} | {judge_mean:.2f} | {judge_Int:.2f} | "
                     "{judge_Float:.2f} | {judge_Str:.2f} | {judge_List:.2f} |".format(**item))
    table = "\n".join(lines)
    (folder / "summary.md").write_text(
        ("# " + (title or "实验 B · v5c 历史回答重评") + "\n\n") +
        ("**仅为小样检查，不用于排名。**\n\n" if title is None and len(by_run["Base"]) != 838 else "") +
        "原题及原标签，使用 MMLongBench v1.1 提示。新均分按题取平均。两列采用不同评分方法。"
        "未回答、无可用回答的源错误及空参考列表记零。具体配置见同目录 plan.json。\n\n" + table + "\n" + note)
    print(table, flush=True)
    return summary


def run(args):
    names = list(SOURCES) if not args.runs else list(dict.fromkeys(["Base", *args.runs]))
    cases, requests, hashes = make_cases(names, args.smoke, prompts(args.prompts), args.model)
    output = args.output_dir
    folder = output / ("smoke" if args.smoke else "full")
    if names != list(SOURCES):
        folder = folder / ("_".join(names))
    plan = dict(mode="smoke" if args.smoke else "full", model=args.model, base_url=args.base_url,
                generation=GENERATION, prompt_sha256=sha(args.prompts), source_sha256=hashes,
                rows=len(cases), routes=dict(Counter(x["route"] for x in cases)),
                unique_requests=len(requests), request_set_hash=fingerprint(sorted(requests)))
    return finish(args, output, folder, plan, cases, requests)


def finish(args, output, folder, plan, cases, requests, *, title=None):
    print(json.dumps(plan["routes"]), f"{len(cases)} rows, {len(requests)} unique requests", flush=True)
    print(f"Report directory: {folder}", flush=True)
    manifest = folder / "plan.json"
    if manifest.exists() and read(manifest) != plan:
        raise SystemExit("Different inputs or judge settings. Choose a new --output-dir.")
    atomic(manifest, plan)
    if args.prepare_only:
        return
    cache = output / "cache"
    done = {}
    recovered = 0
    for key in requests:
        path = cache / (key + ".json")
        if not path.exists() and recover_coverage_error(cache, key, requests[key][1]):
            recovered += 1
        if path.exists():
            data = read(path)
            fields = parse_verdict(data["attempts"][-1]["raw"], requests[key][1])
            if data["request_id"] != key or any(data[k] != v for k, v in fields.items()):
                raise ValueError(f"Inconsistent cache {path}")
            done[key] = data
    print(f"Validated {len(done)}/{len(requests)} cached decisions, including {recovered} recovered.", flush=True)
    if not args.offline:
        serve_requests(args, requests, cache, done)
    if len(done) != len(requests):
        remaining = {k: requests[k][0] for k in requests if k not in done}
        atomic(folder / "pending.json", remaining)
        raise SystemExit(f"Incomplete: {len(remaining)} pending. See errors/ and rerun to resume. No scores published.")
    (folder / "pending.json").unlink(missing_ok=True)
    return report(folder, cases, done, title=title)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:28785/v1")
    p.add_argument("--model", default="p2-extract-v3", help="Served alias for the untrained base Qwen3.5-9B")
    p.add_argument("--prompts", type=Path, default=PROMPTS)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--runs", nargs="+", choices=list(SOURCES), help="Subset of runs, Base always included")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--smoke", action="store_true", help="Use 16 diagnostic questions per run")
    p.add_argument("--prepare-only", action="store_true", help="Check cached answers without contacting a server")
    p.add_argument("--offline", action="store_true", help="Rebuild results from local replies only, with no API calls")
    args = p.parse_args()
    if args.concurrency < 1:
        p.error("concurrency must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another judge client is running in this output directory.")
        run(args)


if __name__ == "__main__":
    main()
