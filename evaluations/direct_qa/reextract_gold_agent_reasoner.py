#!/usr/bin/env python3
"""Replay Agent Reasoner outputs through the candidate-first answer extractor."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from uuid import uuid4

from evidence_input import ROOT
from tqdm import tqdm

from agent import scoring, reasoner
from agent.client import Client
from agent.config import defaults
from agent.launcher import cleanup_guard, gpu_ports, interrupt_handler, port_available, stop_groups, wait_ready
from agent.logging import atomic, read, sha
from agent_reasoner_eval import QuestionAudit, protocol, score_candidate
from evaluate_qwen35_mmlongbench import report
from run_gold_agent_reasoner import DEFAULT_OUTPUT as DEFAULT_SOURCE, DEFAULT_BASELINE, official, rescore_baseline


SCORING_FIELDS = ("pred", "score", "answer_correct", "scoring_status", "scoring_route",
                  "extracted_res", "extraction", "scoring_trace", "error")


def reextract(row, prompt, config, output):
    item = {k: v for k, v in row.items() if k not in SCORING_FIELDS}
    folder = output / "samples" / f"sample_{row['_sample_index']:04d}"
    trace = folder / (uuid4().hex + ".jsonl")
    audit = QuestionAudit(trace, output / "assets", item)
    client = Client(config, audit)
    try:
        score_candidate(item, client, prompt)
        item["status"] = "complete"
    except Exception as exc:
        item.update(status="error", scoring_status="error", error=f"{type(exc).__name__}: {exc}")
    finally:
        client.close()
    item["scoring_trace"] = str(trace)
    atomic(folder / "result.json", item)
    return item


def convert_e2e(row, prompt, config, output):
    """Offline diagnostic only. The adapter and original extractor share one endpoint."""
    item = {k: v for k, v in row.items() if k not in SCORING_FIELDS}
    item["e2e_response"] = item.pop("response")
    item["e2e_generation"] = item.pop("generation", None)
    folder = output / "samples" / f"sample_{row['_sample_index']:04d}"
    trace = folder / (uuid4().hex + ".jsonl")
    audit = QuestionAudit(trace, output / "assets", item)
    client = Client(config, audit)
    item.update(reasoner_trace=str(trace), reasoner_outcome="error")
    try:
        payload = {"question": row["question"], "response": item["e2e_response"]}
        try:
            result = reasoner.reason_v2(client, [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ])
            reasoner.validate_result(result)
            item.update(last_reasoner_result=result, reasoner_outcome=result["status"])
            if result["status"] == "answerable":
                item.update(raw_answer=result["answer"], execution_status="completed",
                            stop_reason="reasoner_answerable")
        except reasoner.ReasonerProtocolFailure as exc:
            item.update(execution_status="error", stop_reason=exc.code, reasoner_outcome="protocol_fallback",
                        reasoner_protocol_failure={"raw_generation": exc.raw, "route": exc.route})
        if item["reasoner_outcome"] == "insufficient":
            item.update(status="not_answered", scoring_status="not_answered")
        else:
            item["scoring_trace"] = str(trace)
            scoring.score(item, row, client)
            item["status"] = "complete"
    except Exception as exc:
        item.update(status="error", scoring_status="error", error=f"{type(exc).__name__}: {exc}")
    finally:
        client.close()
    atomic(folder / "result.json", item)
    return item


def build_report(output, source, results, converting=False):
    rows, paired = [], {}
    counts = Counter()
    for old in source:
        index = old["_sample_index"]
        new = results.get(index)
        if new is None and (converting or old["reasoner_outcome"] in {"answerable", "protocol_fallback"}):
            new = {k: v for k, v in old.items() if k not in SCORING_FIELDS}
            new["status"] = "pending"
        if new is None:
            new = old
        rows.append(new)
        before = old.get("score", 0.0) if old["status"] == "complete" else 0.0
        after = new.get("score", 0.0) if new["status"] == "complete" else 0.0
        if new["status"] != "pending":
            counts["up" if after > before else "down" if after < before else "same"] += 1
        paired[old["benchmark_sample_index"]] = {
            "reasoner_outcome": new.get("reasoner_outcome"), "answer_format": old["answer_format"],
            "old_pred": old.get("pred"), "new_pred": new.get("pred"),
            "old_score": before, "new_score": after, "new_status": new["status"],
        }
    merged = output / "merged.json"
    atomic(merged, rows)
    report(rows, merged)
    pending = sum(row["status"] == "pending" for row in rows)
    scored = sum(row["status"] == "complete" for row in rows)
    acc, f1 = official(source)
    new_acc, new_f1 = official(rows) if results else (None, None)
    atomic(output / "comparison.json", {
        "n": len(source), "pending": pending, "scored": scored, "score_changes": counts,
        "original_extraction": {"accuracy": acc, "f1": f1},
        ("converted_e2e" if converting else "candidate_first_extraction"): {"accuracy": new_acc, "f1": new_f1},
        "per_benchmark_sample": paired,
    })
    lines = ["# Agent Reasoner 固定回答的重抽取对比", "",
             f"共 {len(rows)} 题，已重新评分 {scored}，待重抽取 {pending}。",
             f"原抽取 ACC {acc:.2%}，F1 {f1:.2%}。"]
    if new_acc is not None:
        lines += [f"新抽取 ACC {new_acc:.2%}，F1 {new_f1:.2%}。",
                  f"ACC 变化 {(new_acc - acc) * 100:+.2f} 个百分点。",
                  f"已结束的题中，升分 {counts['up']}，降分 {counts['down']}，持平 {counts['same']}。"]
    if converting:
        lines[0] = "# E2E 原始回答转 Reasoner 协议后使用 Extract v1 评分"
        lines.append(f"转换状态 {dict(Counter(r.get('reasoner_outcome', 'pending') for r in rows))}")
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return int(bool(pending or any(item["status"] not in {"complete", "not_answered"} for item in results.values())))


def run(args):
    converting = getattr(args, "convert_e2e", False)
    source = (args.source_dir or (DEFAULT_BASELINE if converting else DEFAULT_SOURCE)).resolve()
    args.prompt = args.prompt or ROOT / "agent/prompts" / ("e2e_to_reasoner.txt" if converting else "extract_v2.txt")
    suffix = "_protocol_extract_v1" if converting else "_reextract_v2"
    output = (args.output_dir or source.with_name(source.name + suffix)).resolve()
    if output == source:
        raise ValueError("Use a separate output directory for re-extraction.")
    result_path = source / "merged.json"
    source_config = read(source / "run_config.json")
    shard_meta = read(source / "merged.meta.json")["shards"]
    extraction_config = shard_meta[0]["extraction"]
    if any({k: v for k, v in shard["extraction"].items() if k != "base_url"} !=
           {k: v for k, v in extraction_config.items() if k != "base_url"} for shard in shard_meta):
        raise ValueError("Source replicas used different extractors or decoding settings.")
    if (source_config.get("extractor_base_url") or source_config.get("extractor_model") or
            extraction_config["enable_thinking"] or extraction_config["temperature"] != 0):
        raise ValueError("Source must use the same local greedy no-thinking extractor on all replicas.")
    rows = read(result_path)
    if converting:
        if (source_config.get("agent_reasoner_v2") or not source_config.get("evidence_ocr_crops")
                or not all(isinstance(r.get("response"), str) and r["response"].strip() for r in rows)):
            raise ValueError("Expected archived E2E responses for all questions.")
        rows = rescore_baseline(rows)
        if any(r["status"] != "complete" for r in rows):
            raise ValueError("Could not rescore the E2E baseline.")
    if ((not converting and not source_config.get("agent_reasoner_v2")) or not rows or
            len(rows) != source_config["selected_count"] or
            {r["_sample_index"] for r in rows} != set(range(len(rows))) or
            any(r["status"] not in {"complete", "not_answered", "error"} for r in rows)):
        raise ValueError("Expected a finished Agent Reasoner run with saved outputs.")
    prompt = args.prompt.read_text(encoding="utf-8")
    if not prompt.strip():
        raise ValueError("Extraction prompt must be nonempty.")
    eligible = rows if converting else [row for row in rows if row["reasoner_outcome"] in {"answerable", "protocol_fallback"}]
    ids, ports = gpu_ports(args.gpu_ids, args.ports, local=True)
    manifest = {
        "source": str(result_path), "source_sha256": sha(result_path),
        "prompt_sha256": sha(args.prompt), "scorer_sha256": sha(scoring.__file__),
        "request_format": "user: prompt, Question, Candidate_answer, Supporting_analysis",
        "model_path": source_config["model_path"],
        "extractor": {k: v for k, v in extraction_config.items() if k not in {"base_url", "prompt_sha256"}},
    }
    if converting:
        manifest.update(request_format="E2E response -> Reasoner JSON -> Extract v1",
                        protocol=protocol(args.prompt), max_tokens=source_config["max_tokens"])
        print("离线转换 E2E 回答，复用同一个服务执行原版 Extract v1。")
    print(f"{len(rows)} 题，需重抽取 {len(eligible)}，保留原未作答 {len(rows) - len(eligible)}。", flush=True)
    print(f"GPU {ids}，端口 {ports}，每卡客户端并发 {args.concurrency}。输出 {output}", flush=True)
    if args.dry_run:
        print(f"抽取模型 {extraction_config['model']}，提示词 {args.prompt.resolve()}。仅发送文本。", flush=True)
        return 0
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = output / "run_config.json"
        if config_path.exists():
            if read(config_path) != manifest:
                raise ValueError("Saved extraction inputs differ. Use a new output directory.")
        else:
            atomic(config_path, manifest)
        results = {}
        for row in eligible:
            index = row["_sample_index"]
            path = output / "samples" / f"sample_{index:04d}" / "result.json"
            if path.is_file():
                results[index] = read(path)
        todo = [r for r in eligible if results.get(r["_sample_index"], {}).get("status") != "complete"]
        if converting:
            todo = [r for r in todo if results.get(r["_sample_index"], {}).get("status") != "not_answered"]
        if todo:
            launch_extraction(args, source_config, extraction_config, ids, ports, output, prompt, todo, results)
        return build_report(output, rows, results, converting)


def launch_extraction(args, source_config, extractor, ids, ports, output, prompt, todo, results):
    if any(not port_available(port) for port in ports):
        raise ValueError("A selected port is in use. Existing services were left running.")
    servers, pools = [], []
    cfg = defaults()
    cfg["seed"] = extractor["seed"]
    cfg["roles"]["locator"]["model"] = extractor["model"]
    with interrupt_handler():
        try:
            for i, (gpu, port) in enumerate(zip(ids, ports)):
                server_dir = output / f"server{i}"
                server_dir.mkdir(exist_ok=True)
                env = dict(os.environ, GPU_IDS=str(gpu), PORT=str(port), TENSOR_PARALLEL_SIZE="1",
                           PYTHON_BIN=sys.executable, MODEL_PATH=source_config["model_path"],
                           DTYPE="bfloat16", MAX_PAGES="0", PROFILE_IMAGE_EDGE="0",
                           MAX_MODEL_LEN=str(source_config["max_model_len"]),
                           MAX_NUM_SEQS=str(source_config["max_num_seqs"]),
                           MAX_NUM_BATCHED_TOKENS=str(source_config["max_num_batched_tokens"]),
                           VLLM_GPU_MEMORY_UTILIZATION=str(source_config["gpu_memory_utilization"]),
                           ENABLE_PREFIX_CACHING=str(int(source_config["enable_prefix_caching"])),
                           MODEL_SEED=str(extractor["seed"]), ENFORCE_EAGER=str(int(source_config["enforce_eager"])),
                           MM_PROCESSOR_CACHE_GB="0", VLLM_USE_FLASHINFER_SAMPLER="0",
                           VLLM_BATCH_INVARIANT=str(int(extractor["batch_invariant"])),
                           SERVER_LOGDIR=str(server_dir))
                with (server_dir / "launcher.log").open("a") as log:
                    servers.append(subprocess.Popen(
                        ["bash", str(Path(__file__).with_name("serve_qwen35_mmlongbench.sh"))],
                        env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
            wait_ready(servers, ports, cfg, args.ready_timeout)
            futures = {}
            for slot, port in enumerate(ports):
                config = {**cfg, "roles": {**cfg["roles"], "extractor": {
                    **cfg["roles"]["extractor"], "url": f"http://127.0.0.1:{port}/v1", "model": extractor["model"],
                    "max_tokens": extractor["max_tokens"], "thinking": False, "timeout": 600,
                }}}
                worker = reextract
                if getattr(args, "convert_e2e", False):
                    worker = convert_e2e
                    config["reasoner_v2"] = True
                    config["roles"]["reasoner"] = {**config["roles"]["extractor"],
                                                   "max_tokens": source_config["max_tokens"]}
                pool = ThreadPoolExecutor(max_workers=args.concurrency)
                pools.append(pool)
                for row in todo[slot::len(ports)]:
                    futures[pool.submit(worker, row, prompt, config, output)] = row["_sample_index"]
            for future in tqdm(as_completed(futures), total=len(futures), desc="重抽取", unit="题"):
                results[futures[future]] = future.result()
        finally:
            with cleanup_guard():
                for pool in pools:
                    pool.shutdown(wait=False, cancel_futures=True)
                stop_groups(servers, signal.SIGTERM, 10)
                for pool in pools:
                    pool.shutdown(wait=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--convert-e2e", action="store_true", help="Offline E2E to Reasoner JSON, then original Extract v1")
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--prompt", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--gpu-ids", default="0")
    parser.add_argument("--ports", default="8051")
    parser.add_argument("--concurrency", type=int, default=48, help="Client concurrency per GPU")
    parser.add_argument("--ready-timeout", type=float, default=1200)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.concurrency < 1 or args.ready_timeout <= 0:
        parser.error("Concurrency and ready timeout must be positive.")
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    except KeyboardInterrupt:
        print("已中断。逐题结果已保存，重跑同一命令可继续。", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
