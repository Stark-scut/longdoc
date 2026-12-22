#!/usr/bin/env python3
"""Compare the Agent Reasoner v2 protocol with a completed gold OCR/crop E2E run."""

import argparse
import ast
from collections import Counter
import json
from pathlib import Path

import evaluate_qwen35_mmlongbench as direct
from evidence_input import EvidenceInput
from agent.logging import sha
from agent_reasoner_eval import protocol
import run_replicas


OUTPUT = direct.WORKDIR / "output/mmlongbench"
DEFAULT_BASELINE = OUTPUT / "qwen35_gold_ocr_crops"
DEFAULT_OUTPUT = OUTPUT / "qwen35_gold_ocr_crops_agent_reasoner_v2"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def preflight(baseline, prompt_path=None, candidate_prompt=None):
    config = read(baseline / "run_config.json")
    input_path = baseline / "answerable_samples.json"
    old_path = baseline / "merged.json"
    if not config["evidence_ocr_crops"] or config["truncate_long_documents"]:
        raise ValueError("The baseline must be a gold OCR/crop run with full evidence.")
    input_hash = sha(input_path)
    if input_hash != config["input_sha256"]:
        raise ValueError("Baseline sample list no longer matches its recorded hash.")
    samples = read(input_path)
    if len(samples) != config["selected_count"] or not samples:
        raise ValueError("Baseline sample count does not match its configuration.")
    old = {row["_sample_index"]: row for row in read(old_path)}
    if set(old) != set(range(len(samples))):
        raise ValueError("Baseline results do not cover the whole cohort.")
    paths = direct.sample_page_sets(Path(config["images_dir"]), samples)
    evidence = EvidenceInput(paths, config["blocks"], config["crop_root"])
    if evidence.metadata != config["evidence_content"]:
        raise ValueError("The current OCR/page/crop fingerprint differs from the baseline.")
    for i, (sample, page_set) in enumerate(zip(samples, paths)):
        row = old[i]
        page_labels = sample["evidence_pages"]
        gold = ast.literal_eval(page_labels) if isinstance(page_labels, str) else page_labels
        if (sample["answer"] == "Not answerable" or
                sample["input_page_indices"] != sorted({page - 1 for page in gold}) or
                any(row.get(k) != v for k, v in sample.items()) or
                row.get("generation_input") != evidence.describe(page_set) or
                row["status"] not in {"complete", "error"}):
            raise ValueError(f"Baseline question or evidence does not match at position {i}.")
    manifest = {
        "baseline_dir": str(baseline), "baseline_results_sha256": sha(old_path),
        "input_sha256": input_hash, "questions": len(samples), "evidence_content": evidence.metadata,
        "model_path": config["model_path"], "protocol": protocol(prompt_path, candidate_prompt),
        "baseline_failed": sum(row["status"] != "complete" for row in old.values()),
    }
    return config, old, manifest


def reference_run(directory, manifest):
    runtime = read(directory / "run_config.json")
    if (directory / "comparison_inputs.json").is_file():
        saved = read(directory / "comparison_inputs.json")
    else:
        # A frozen re-extraction inherits the generation manifest from its source.
        if runtime.get("request_format") != "user: prompt, Question, Candidate_answer, Supporting_analysis":
            raise ValueError("Expected a Reasoner run or a candidate-first re-extraction.")
        source = Path(runtime["source"])
        if sha(source) != runtime["source_sha256"]:
            raise ValueError("Reference Reasoner outputs changed after re-extraction.")
        saved = read(source.parent / "comparison_inputs.json")
        saved["protocol"].pop("extract.txt", None)
        saved["protocol"]["candidate_first"] = runtime["prompt_sha256"]
        saved["protocol"]["scoring.py"] = runtime["scorer_sha256"]
        runtime = read(source.parent / "run_config.json")
    shared_fields = ("baseline_results_sha256", "input_sha256", "questions", "evidence_content", "model_path")
    if any(saved[key] != manifest[key] for key in shared_fields):
        raise ValueError("Reference Reasoner run does not match the E2E cohort, evidence, or model.")
    prompt_keys = {"reasoner_v2.txt", "reasoner_prompt"}
    if ({k: v for k, v in saved["protocol"].items() if k not in prompt_keys} !=
            {k: v for k, v in manifest["protocol"].items() if k not in prompt_keys}):
        raise ValueError("Reference and candidate runs use different Reasoner or scoring code.")
    path = directory / "merged.json"
    rows = {row["_sample_index"]: row for row in read(path)}
    if (set(rows) != set(range(manifest["questions"])) or
            any(row["status"] not in {"complete", "not_answered", "error"} for row in rows.values())):
        raise ValueError("Reference Reasoner run must have finished the full cohort.")
    manifest["reasoner_reference"] = {"directory": str(directory), "results_sha256": sha(path)}
    return rows, runtime


def outcome_counts(rows):
    return Counter("unscored" if row["status"] != "complete" else
                   "full" if row["score"] == 1 else "partial" if row["score"] > 0 else "zero"
                   for row in rows)


def official(rows):
    return direct.scorer.eval_acc_and_f1([
        {**row, "score": row["score"] if row["status"] == "complete" else 0.0,
         "pred": row["pred"] if row["status"] == "complete" else "Failed to answer"} for row in rows])


def rescore_baseline(rows):
    corrected = []
    for row in rows:
        try:
            pred = direct.parse_prediction(row["extracted_res"])
            score = direct.official_score(row, pred)
        except (KeyError, IndexError, SyntaxError, ValueError, TypeError):
            corrected.append(row)
        else:
            corrected.append({**row, "status": "complete", "pred": pred, "score": score})
    return corrected


def align(rows, new):
    historical = [rows[row["_sample_index"]] for row in new]
    if any(any(a[key] != b[key] for key in ("benchmark_sample_index", "doc_id", "question", "answer",
                                          "answer_format", "input_page_indices"))
           for a, b in zip(historical, new)):
        raise ValueError("Paired rows differ in identity or gold input pages.")
    if any(b.get("generation_input") != a["generation_input"] for a, b in zip(historical, new)
           if b.get("generation_input") is not None):
        raise ValueError("The Reasoner evidence manifest differs from the baseline.")
    return historical


def compare(output, baseline_rows, reference_rows=None, prompt_path=None):
    new = sorted(read(output / "merged.json"), key=lambda row: row["_sample_index"])
    historical = align(baseline_rows, new)
    old = rescore_baseline(historical)
    rescored = [a["benchmark_sample_index"] for original, a in zip(historical, old)
                if (original["status"], original.get("score")) != (a["status"], a.get("score"))]
    counts = outcome_counts(old), outcome_counts(new)
    acc_original, f1_original = official(historical)
    acc_a, f1_a = official(old)
    pending = sum(row["status"] in {"pending", "predicted"} for row in new)
    has_results = pending < len(new)
    acc_b, f1_b = official(new) if has_results else (None, None)
    detail = {}
    for a, b in zip(old, new):
        index = b["benchmark_sample_index"]
        raw_score = None
        if b.get("raw_answer"):
            try:
                raw_score = direct.official_score(b, b["raw_answer"])
            except (IndexError, SyntaxError, ValueError, TypeError):
                pass
        score_a = a.get("score", 0.0) if a["status"] == "complete" else 0.0
        score_b = b["score"] if b["status"] == "complete" else (0.0 if has_results else None)
        detail[index] = {
            "e2e_status": a["status"], "reasoner_status": b["status"], "e2e_score": score_a,
            "reasoner_score": score_b, "raw_answer_score": raw_score,
            "reasoner_outcome": b.get("reasoner_outcome"), "parse_route": b.get("reasoner_parse_route"),
            "failure_code": b.get("reasoner_failure_code"), "scoring_status": b.get("scoring_status"),
            "scoring_route": b.get("scoring_route"),
        }
    transitions = Counter("up" if row["reasoner_score"] > row["e2e_score"] else
                          "down" if row["reasoner_score"] < row["e2e_score"] else "same"
                          for row in detail.values() if row["reasoner_score"] is not None)
    reasoner_outcomes = Counter(row["reasoner_outcome"] or row["reasoner_status"] for row in detail.values())
    parse_routes = Counter(row["parse_route"] for row in detail.values() if row["parse_route"])
    lost = [index for index, row in detail.items() if row["raw_answer_score"] == 1
            and row["reasoner_status"] not in {"pending", "predicted"} and row["reasoner_score"] < 1]
    rescued = [index for index, row in detail.items() if row["raw_answer_score"] is not None and
               row["raw_answer_score"] < 1 and row["reasoner_score"] == 1]
    extract_errors = [index for index, row in detail.items() if row["scoring_status"] == "error"]
    result = {
        "questions": len(new), "pending": pending,
        "e2e_original": {"accuracy": acc_original, "f1": f1_original, **outcome_counts(historical)},
        "e2e": {"accuracy": acc_a, "f1": f1_a, **counts[0]},
        "baseline_score_changes_with_current_scorer": rescored,
        "agent_reasoner": {"accuracy": acc_b, "f1": f1_b, **counts[1]},
        "score_changes": transitions, "reasoner_outcomes": reasoner_outcomes, "parse_routes": parse_routes,
        "raw_full_final_below_full": lost, "raw_below_full_final_full": rescued,
        "extract_or_score_errors": extract_errors, "per_benchmark_sample": detail,
    }
    prompt_name = prompt_path.name if prompt_path else "reasoner_v2.txt"
    lines = [f"# Gold 页 E2E 与 Agent Reasoner（{prompt_name}）", "",
             f"配对题数 {len(new)}。Agent Reasoner 待完成 {pending}。",
             f"E2E 归档 ACC {acc_original:.2%}，F1 {f1_original:.2%}。",
             f"表中 E2E 使用当前评分器复算已有抽取结果，分数或评分状态变化 {len(rescored)} 题。",
             "", "| 指标 | E2E（同评分器） | Agent Reasoner |", "| --- | ---: | ---: |"]
    for metric, value_a, value_b in (("ACC", acc_a, acc_b), ("F1", f1_a, f1_b)):
        displayed = f"{value_b:.2%}" if value_b is not None else "未评测"
        lines.append(f"| 官方 {metric} | {value_a:.2%} | {displayed} |")
    for key, label in (("full", "满分"), ("partial", "部分得分"), ("zero", "已评分且得 0"), ("unscored", "未评分")):
        lines.append(f"| {label} | {counts[0][key]} | {counts[1][key]} |")
    if has_results:
        lines.extend(["", "计算总体指标时，未评分和待完成题按 0 计入。",
                      f"ACC 变化 {(acc_b-acc_a)*100:+.2f} 个百分点。",
                      f"逐题升分 {transitions['up']}，降分 {transitions['down']}，持平 {transitions['same']}。",
                      f"Reasoner 结果 {dict(reasoner_outcomes)}。",
                      f"输出解析路径 {dict(parse_routes)}。",
                      f"原始 answer 直评满分、抽取评分后低于满分 {len(lost)} 题。",
                      f"原始 answer 直评低于满分、抽取评分后满分 {len(rescued)} 题。",
                      f"抽取或评分异常 {len(extract_errors)} 题。"])
    else:
        lines.extend(["", "Agent Reasoner 暂无已结束的题目，无法计算分差。"])
    if reference_rows is not None:
        reference = align(reference_rows, new)
        reference_acc, reference_f1 = official(reference)
        reference_outcomes = Counter(row.get("reasoner_outcome") for row in reference)
        paired = Counter()
        for old_row, new_row in zip(reference, new):
            old_score = old_row.get("score", 0.0)
            new_score = new_row.get("score", 0.0)
            if has_results:
                paired["up" if new_score > old_score else "down" if new_score < old_score else "same"] += 1
            detail[new_row["benchmark_sample_index"]]["reference_reasoner_score"] = old_score
            detail[new_row["benchmark_sample_index"]]["reference_reasoner_outcome"] = old_row.get("reasoner_outcome")
        result["reference_reasoner"] = {
            "accuracy": reference_acc, "f1": reference_f1, **outcome_counts(reference),
            "outcomes": reference_outcomes,
            "accuracy_change": acc_b - reference_acc if has_results else None, "score_changes": paired,
        }
        lines.extend(["", "## 与原 Reasoner 对照", "",
                      f"参考 run 的 ACC {reference_acc:.2%}，F1 {reference_f1:.2%}。",
                      f"参考 run 有 {reference_outcomes['insufficient']} 道 insufficient，"
                      f"本次已记录 {reasoner_outcomes['insufficient']} 道。"])
        if has_results:
            lines.extend([f"相对原 Reasoner 的 ACC 变化 {(acc_b-reference_acc)*100:+.2f} 个百分点。",
                          f"逐题升分 {paired['up']}，降分 {paired['down']}，持平 {paired['same']}。"])
    direct.save_json(output / "comparison.json", result)
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"配对报告已写入 {output / 'comparison.md'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--candidate-prompt", type=Path, help="Candidate-first extraction prompt for Agent Reasoner")
    parser.add_argument("--reasoner-prompt", type=Path, help="Alternative Reasoner system prompt")
    parser.add_argument("--reference-reasoner-dir", type=Path, help="Completed Reasoner run for a paired comparison")
    parser.add_argument("--gpu-ids")
    parser.add_argument("--ports")
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--max-num-seqs", type=int, help="Override the archived per-GPU vLLM sequence limit")
    parser.add_argument("--no-document-scheduling", action="store_true",
                        help="Schedule independent questions without PDF warmup or window limits. Retain shard assignment.")
    parser.add_argument("--limit", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--compare-only", action="store_true")
    args = parser.parse_args(argv)
    if args.max_num_seqs is not None and args.max_num_seqs < 1:
        parser.error("--max-num-seqs must be positive")
    baseline = args.baseline_dir.resolve()
    prompt_path = args.reasoner_prompt.resolve() if args.reasoner_prompt else None
    reference_dir = args.reference_reasoner_dir.resolve() if args.reference_reasoner_dir else None
    default_output = OUTPUT / f"qwen35_gold_ocr_crops_agent_{prompt_path.stem}" if prompt_path else DEFAULT_OUTPUT
    output = (args.output_dir or default_output).resolve()
    if output in {baseline, reference_dir} or args.limit < 0:
        parser.error("Use a separate output directory and a nonnegative limit.")
    try:
        config, rows, manifest = preflight(baseline, prompt_path, args.candidate_prompt)
        reference_rows, runtime = reference_run(reference_dir, manifest) if reference_dir else (None, {})
        path = output / "comparison_inputs.json"
        if path.exists() and read(path) != manifest:
            raise ValueError("Existing output uses a different baseline or Reasoner protocol.")
        print(f"已逐题核对 E2E 基线的 {len(rows)} 道可答题、标注页、OCR 和 crop。", flush=True)
        if args.compare_only:
            if not path.is_file():
                raise ValueError("Missing prepared comparison manifest.")
            compare(output, rows, reference_rows, prompt_path)
            return 0
        if not args.dry_run and not path.exists():
            direct.save_json(path, manifest)
        if args.prepare_only:
            print(f"配对输入已就绪 {path}", flush=True)
            return 0
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    command = ["--input", str(baseline / "answerable_samples.json"), "--output-dir", str(output),
               "--agent-reasoner-v2", "--evidence-ocr-crops", "--no-truncate-long-documents",
               "--gpu-ids", args.gpu_ids or runtime.get("gpu_ids", "0,5"),
               "--ports", args.ports or runtime.get("ports", "8047,8048"), "--limit", str(args.limit),
               "--concurrency", str(args.concurrency if args.concurrency is not None
                                    else runtime.get("concurrency", config["concurrency"]))]
    if args.no_document_scheduling:
        command.append("--no-document-scheduling")
        config["document_warmup"] = False
    if args.max_num_seqs is not None:
        config["max_num_seqs"] = args.max_num_seqs
    if args.candidate_prompt:
        command.extend(("--candidate-prompt", str(args.candidate_prompt.resolve())))
    if prompt_path:
        command.extend(("--reasoner-prompt", str(prompt_path)))
    for key in ("model_path", "images_dir", "blocks", "crop_root", "shard_strategy", "max_model_len",
                "max_pixels", "max_tokens", "extract_max_tokens", "seed", "max_num_seqs",
                "max_num_batched_tokens", "mm_processor_cache_gb", "gpu_memory_utilization",
                "document_window", "warmup_concurrency", "extraction_concurrency",
                "document_token_budget", "page_content_cache_mb"):
        command.extend(("--" + key.replace("_", "-"), str(config[key])))
    for key in ("document_warmup", "enable_prefix_caching", "enforce_eager", "batch_invariant"):
        command.append(("--" if config[key] else "--no-") + key.replace("_", "-"))
    if args.dry_run:
        command.append("--dry-run")
    result = run_replicas.main(command)
    if not args.dry_run and (output / "merged.json").is_file():
        compare(output, rows, reference_rows, prompt_path)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
