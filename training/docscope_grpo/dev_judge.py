"""Score frozen Dev rollouts locally with DocScope's camera-ready answer prompt."""
import argparse
from collections import Counter, defaultdict
import fcntl
import json
import os
from pathlib import Path

from agent.launcher import check_gpus
from agent.logging import atomic, fingerprint, read, sha
from agent.reasoner_json_recovery import recover
from training.reasoner_rl.docscope import D, W, jsonl, lines
from .dev_infer import DEFAULT_OUT
from .prepare import BASE
from .reward import number

PROMPT = W / "DocScope/code/eval/camera_ready/prompts/answer.txt"
SCHEMA = {"type": "object", "properties": {"consistent": {"type": "boolean"},
          "reason": {"type": "string"}}, "required": ["consistent", "reason"],
          "additionalProperties": False}
CONTEXT = 4096
MAX_OUTPUT = 512


def candidate(raw):
    route, parsed = recover(raw, answer_field="answer", allow_string_missing=True)
    if parsed is None or route == "plain_text":
        # Match score_question's fallback, but keep it separate in difficulty reports.
        return "raw_fallback", route, raw
    if parsed["status"] == "insufficient":
        return "insufficient", route, "Unanswerable"
    return "answerable", route, parsed["answer"]


def prepare(source):
    template = PROMPT.read_text()
    cases = [q for q in read(D / "benchmark.json") if q["split"] == "dev"]
    generations = list(lines(source))
    keys = {(r["dev_index"], r["sample_index"]) for r in generations}
    expected = {(i, j) for i in range(len(cases)) for j in range(8)}
    if len(cases) != 394 or keys != expected or len(keys) != len(generations):
        raise ValueError("Expected 394 Dev questions with eight distinct samples each")
    requests = {}
    for row in generations:
        q = cases[row["dev_index"]]
        gt = q["answer"]
        if (row["qid"], row["question"], row["is_answerable"], row["gold_answer"]) != (
                q["id"], q["question"], gt["is_answerable"], gt["answer_text"]):
            raise ValueError(f"Dev reference mismatch: {row['qid']}")
        gold = gt["answer_text"] if gt["is_answerable"] else "Unanswerable"
        status, route, answer = candidate(row["raw_output"])
        prompt = template.format(question=q["question"], gold_answer=gold, model_answer=answer)
        key = fingerprint([q["id"], prompt])
        requests[key] = prompt
        row.update(judge_key=key, model_answer=answer, judge_gold=gold,
                   answer_source=status, parse_route=route)
    generations.sort(key=lambda r: (r["dev_index"], r["sample_index"]))
    return generations, requests


def render(requests):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    prompts = {}
    for key, text in requests.items():
        prompt = tok.apply_chat_template([{"role": "user", "content": text}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompts[key] = {"prompt_token_ids": tok.encode(prompt, add_special_tokens=False)}
    longest = max(len(p["prompt_token_ids"]) for p in prompts.values())
    print(f"Longest prompt: {longest} tokens, context: {CONTEXT}")
    if longest + MAX_OUTPUT > CONTEXT:
        raise ValueError("Refusing to truncate a judge prompt")
    return prompts


def parse(text):
    try:
        value = json.loads(text)
    except ValueError:
        return None
    if (isinstance(value, dict) and type(value.get("consistent")) is bool
            and isinstance(value.get("reason"), str) and value["reason"].strip()):
        return {"consistent": value["consistent"], "reason": value["reason"]}
    return None


def run(prompts, out, gpu, concurrency, retry_max_tokens=MAX_OUTPUT):
    cache = out / "judgments"
    done = {}
    for key in prompts:
        path = cache / f"{key}.json"
        if path.is_file():
            saved = read(path)
            if saved["key"] != key or parse(saved["raw"]) != saved["decision"] or not saved["decision"]:
                raise ValueError(f"Invalid cached judgment: {path}")
            done[key] = saved["decision"]
    todo = [k for k in prompts if k not in done]
    if not todo:
        return done
    # A token-limit retry keeps the original prompt, model, and decoding policy.
    # Do not change the initial budget for requests that have never run.
    limits = {}
    for key in todo:
        previous = out / "invalid" / f"{key}.json"
        truncated = previous.exists() and read(previous)["finish_reason"] == "length"
        limit = retry_max_tokens if truncated else MAX_OUTPUT
        if len(prompts[key]["prompt_token_ids"]) + limit > CONTEXT:
            raise ValueError(f"Judge retry exceeds context for {key}. Reduce --retry-max-tokens.")
        limits[key] = limit
    print(f"Cached {len(done)}, pending {len(todo)}, output budgets: {dict(Counter(limits.values()))}")
    check_gpus([gpu])
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    model = LLM(model=str(BASE), tensor_parallel_size=1, dtype="bfloat16", seed=42,
                max_model_len=CONTEXT, gpu_memory_utilization=0.80, enforce_eager=True,
                max_num_seqs=concurrency, max_num_batched_tokens=4096, enable_chunked_prefill=True,
                enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0})
    for start in range(0, len(todo), 2 * concurrency):
        batch = todo[start:start + 2 * concurrency]
        params = [SamplingParams(temperature=0, max_tokens=limits[k], seed=42,
                                 structured_outputs=StructuredOutputsParams(json=SCHEMA)) for k in batch]
        results = model.generate([prompts[k] for k in batch], params, use_tqdm=False)
        for key, result in zip(batch, results, strict=True):
            reply = result.outputs[0]
            decision = parse(reply.text) if reply.finish_reason == "stop" else None
            record = dict(key=key, raw=reply.text, decision=decision, finish_reason=reply.finish_reason,
                          max_tokens=limits[key])
            if decision is None:
                folder = "invalid_retries" if limits[key] > MAX_OUTPUT else "invalid"
                atomic(out / folder / f"{key}.json", record)
                continue
            atomic(cache / f"{key}.json", record)
            done[key] = decision
        print(f"Valid judgments: {len(done)}/{len(prompts)}", flush=True)
    if len(done) != len(prompts):
        raise RuntimeError("Invalid judge responses saved in invalid/. No final metrics. Rerun to retry.")
    return done


def report(rows, decisions, out):
    groups = defaultdict(list)
    review = []
    for row in rows:
        result = decisions[row["judge_key"]]
        row.update(result)
        groups[row["qid"]].append(row)
        flags = []
        if row["finish_reason"] == "length":
            flags.append("truncated")
        if row["answer_source"] == "raw_fallback":
            flags.append("raw_fallback")
        gold, pred = row["judge_gold"], row["model_answer"]
        if gold.strip() == pred.strip() and not row["consistent"]:
            flags.append("identical_rejected")
        if number(gold) is not None and number(pred) is not None:
            if (number(gold) == number(pred)) != row["consistent"]:
                flags.append("numeric_disagreement")
        if flags:
            review.append(dict(row, flags=flags))
    difficulty = []
    for group in groups.values():
        q = group[0]
        hits = sum(r["consistent"] for r in group)
        structured = sum(r["consistent"] and r["answer_source"] == "answerable" for r in group)
        difficulty.append(dict(qid=q["qid"], doc_id=q["doc_id"], dev_index=q["dev_index"],
            question=q["question"], is_answerable=q["is_answerable"], gold_answer=q["judge_gold"],
            correct=hits, total=len(group), accuracy=hits/len(group),
            structured_answer_correct=structured if q["is_answerable"] else None,
            insufficient=sum(r["answer_source"] == "insufficient" for r in group),
            raw_fallback=sum(r["answer_source"] == "raw_fallback" for r in group),
            truncated=sum(r["finish_reason"] == "length" for r in group),
            unique_candidates=len({r["judge_key"] for r in group})))
    summary = dict(rollouts=len(rows), unique_judgments=len(decisions), review_rows=len(review))
    for name, subset in [("all", difficulty), ("answerable", [q for q in difficulty if q["is_answerable"]]),
                         ("unanswerable", [q for q in difficulty if not q["is_answerable"]])]:
        summary[name] = dict(questions=len(subset), accuracy=sum(q["accuracy"] for q in subset)/len(subset),
                             correct_out_of_8=dict(sorted(Counter(q["correct"] for q in subset).items())))
    summary["answerable"]["structured_correct_out_of_8"] = dict(sorted(Counter(
        q["structured_answer_correct"] for q in difficulty if q["is_answerable"]).items()))
    jsonl(out / "scored.jsonl", rows)
    jsonl(out / "difficulty.jsonl", difficulty)
    jsonl(out / "review.jsonl", review)
    atomic(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_OUT / "generations.jsonl")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUT / "judge_qwen35_9b_docscope")
    p.add_argument("--gpu", type=int, default=6)
    p.add_argument("--concurrency", type=int, default=48)
    p.add_argument("--retry-max-tokens", type=int, default=MAX_OUTPUT,
                   help="Only for previously truncated judge requests, e.g. 2048")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.gpu < 0 or args.concurrency < 1:
        p.error("Invalid GPU or concurrency")
    if not MAX_OUTPUT <= args.retry_max_tokens < CONTEXT:
        p.error(f"--retry-max-tokens must be in [{MAX_OUTPUT}, {CONTEXT})")
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(args.gpu),
                      HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false",
                      VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_USE_FLASHINFER_SAMPLER="0",
                      VLLM_USE_V2_MODEL_RUNNER="0", AGENT_REQUIRE_IDLE="1")
    for key in ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE", "LOCAL_RANK",
                "LOCAL_WORLD_SIZE", "NPROC_PER_NODE"):
        os.environ.pop(key, None)
    rows, requests = prepare(args.input)
    print(f"{len(rows)} rollouts, {len(requests)} unique requests, GPU {args.gpu}")
    print(Counter(r["answer_source"] for r in rows))
    prompts = render(requests)
    if args.dry_run:
        return
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = dict(model=str(BASE), prompt=str(PROMPT), prompt_sha=sha(PROMPT),
                      input_sha=sha(args.input), token_ids_sha=fingerprint(prompts),
                      max_tokens=MAX_OUTPUT, temperature=0, seed=42, thinking=False, schema=SCHEMA)
        manifest = out / "manifest.json"
        if manifest.exists() and read(manifest) != config:
            raise ValueError("Judge configuration changed. Use a new --output-dir.")
        atomic(manifest, config)
        decisions = run(prompts, out, args.gpu, args.concurrency, args.retry_max_tokens)
        report(rows, decisions, out)
        print("Saved:", out)


if __name__ == "__main__":
    main()
