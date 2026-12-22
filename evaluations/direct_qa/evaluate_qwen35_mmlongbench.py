#!/usr/bin/env python3
"""Qwen3.5 + vLLM：全部 PDF 页图 → 回答 → 模型抽取短答案 → 官方评分。

基于归档 scripts/evaluate_mmlongbench_direct.py，使用本地部署的 Qwen3.5。
可选整页前缀截断超长文档。依赖 requests、Pillow、tqdm。API key 仅从环境变量读取；本地无认证服务无需 key。
先运行 serve_qwen35_mmlongbench.sh；--dry-run 检查数据，--limit 2 做冒烟测试。
"""

import argparse
import ast
import base64
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from partitioning import partition_metadata, shard_assignments
from document_scheduler import PageContentCache, run_document_pipeline

import requests
from tqdm import tqdm

WORKDIR = next(p for p in Path(__file__).resolve().parents if (p / ".gitignore").is_file())
ROOT = WORKDIR / "aaai_commit_20260803" / "aaai_commit"
EVAL_DIR = ROOT / "MMLongBench-Doc" / "eval"
SCORER_PATH = EVAL_DIR / "eval_score.py"
if not SCORER_PATH.is_file(): SCORER_PATH = WORKDIR / "agent/metrics/mmlongbench.py"
EXTRACTION_PROMPT_PATH = EVAL_DIR / "prompt_for_answer_extraction.md"
if not EXTRACTION_PROMPT_PATH.is_file(): EXTRACTION_PROMPT_PATH = WORKDIR / "agent/prompts/extract.txt"
spec = importlib.util.spec_from_file_location("mmlb_official_score", SCORER_PATH)
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)
# 原评分函数会打印 List 的比较过程；仅禁用该模块的打印，避免并发时重定向全局 stdout。
scorer.print = lambda *args, **kwargs: None
INSTRUCTION = (
    "Read all pages of the document and answer the question based on the document. "
    "If the question cannot be answered from the document, answer 'Not answerable'."
)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def page_paths(images_dir, doc_id):
    folder = images_dir / Path(doc_id).stem
    pages = sorted(folder.glob("page_*.png"), key=page_index)
    indexes = [page_index(path) for path in pages]
    if not pages or indexes != list(range(len(pages))):
        raise ValueError(f"页图不存在或页号不连续（应从 page_0.png 开始）：{folder}")
    return tuple(pages)


def page_index(path):
    return int(path.stem.split("_")[-1])


def select_input_pages(paths, sample):
    indices = sample.get("input_page_indices")
    if indices is None:
        return paths
    if (not isinstance(indices, list) or not indices or
            any(type(index) is not int or not 0 <= index < len(paths) for index in indices) or
            indices != sorted(set(indices))):
        raise ValueError(f"Invalid input_page_indices for {sample['doc_id']}: {indices!r}")
    return tuple(paths[index] for index in indices)


def sample_page_sets(images_dir, samples):
    documents = {sample["doc_id"] for sample in samples}
    paths = {doc: page_paths(images_dir, doc) for doc in documents}
    return [select_input_pages(paths[sample["doc_id"]], sample) for sample in samples]


def evidence_inputs(args, samples, page_sets):
    if not args.evidence_ocr_crops:
        return None
    if args.truncate_long_documents:
        raise ValueError('OCR/crop evidence inputs require --no-truncate-long-documents')
    if not args.blocks or not args.crop_root:
        raise ValueError('OCR/crop evidence inputs require --blocks and --crop-root')
    if any(sample.get('input_page_indices') is None for sample in samples):
        raise ValueError('OCR/crop mode requires explicit input_page_indices for every question; use the gold-evidence runner')
    from evidence_input import EvidenceInput
    return EvidenceInput(page_sets, args.blocks, args.crop_root, doclens=getattr(args, "doclens_input", False))


def input_image_info(paths, evidence=None, max_pixels=None):
    """Preserve native full pages; crops follow the same pixel cap as Reasoner.

    Large crops may be resized by the model processor. Capped area is an upper
    estimate for their aligned visual tokens, not an OCR/text token estimate.
    """
    tokens, largest_page = native_page_info(paths)
    if evidence:
        tokens += sum(min(native_page_info((image,))[0], max_pixels // 1024)
                      for image in evidence.image_paths(paths) if image not in paths)
    return tokens, largest_page


@lru_cache(maxsize=256)
def native_page_info(paths):
    """Qwen3.5-9B: patch_size=16, merge_size=2，预处理对齐到 32。

    只读取文件头；这里的视觉 token 估计不包括文本和图像分隔符。
    """
    from PIL import Image
    tokens, largest = 0, 0
    for path in paths:
        with Image.open(path) as im:
            width, height = im.size
        aligned_width = max(32, round(width / 32) * 32)
        aligned_height = max(32, round(height / 32) * 32)
        pixels = aligned_width * aligned_height
        tokens += pixels // 1024
        largest = max(largest, pixels)
    return tokens, largest


_page_content_cache = PageContentCache()


def page_content(paths):
    return _page_content_cache.get(paths, _build_page_content)


def _build_page_content(paths):
    content = [{"type": "text", "text": INSTRUCTION}]
    for path in paths:
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        content.extend([
            {"type": "text", "text": f"Page {page_index(path) + 1}:"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
        ])
    return content

class InputBudgetExceeded(ValueError):
    pass


@lru_cache(maxsize=256)
def page_visual_tokens(paths):
    return tuple(native_page_info((path,))[0] for path in paths)


def prefix_pages(paths, question, context_limit, output_tokens, input_limit):
    """Keep a whole-page prefix, reserving output plus conservative text/template room."""
    budget = min(input_limit, context_limit - output_tokens)
    # UTF-8 byte count conservatively covers question/instruction text tokens;
    # page labels/vision delimiters have their own allowance.
    text_reserve = len((INSTRUCTION + "\nQuestion: " + question).encode("utf-8")) + 512
    used = text_reserve
    count = 0
    costs = page_visual_tokens(paths)
    for cost in costs:
        if used + cost + 16 > budget:
            break
        used += cost + 16
        count += 1
    if count == 0:
        raise ValueError("Input budget cannot fit the question and one complete page image")
    selected = paths[:count]
    metadata = {
        "policy": "whole-page-prefix-v1", "applied": count < len(paths),
        "original_pages": len(paths), "kept_pages": count, "dropped_pages": len(paths) - count,
        "kept_page_indices": [page_index(path) for path in selected], "input_token_limit": budget,
        "requested_input_token_limit": input_limit, "context_limit": context_limit,
        "output_token_budget": output_tokens, "estimated_visual_tokens": sum(costs[:count]),
        "estimated_prompt_tokens_with_reserve": used, "text_template_token_reserve": text_reserve,
        "context_retries": 0,
        "note": "Image token counts are estimated at native 32-pixel alignment; text/template room is reserved. Whole images are never cut.",
    }
    return selected, metadata


def context_overflow(error):
    text = str(error).lower()
    return "http 400" in text and any(term in text for term in (
        "maximum context", "context length", "max_model_len", "longer than the maximum"))


def evidence_generation_messages(question, evidence, instruction=INSTRUCTION):
    return [{"role": "user", "content": [
        {"type": "text", "text": instruction}, *evidence,
        {"type": "text", "text": "Question: " + question},
    ]}]


def generation_messages(paths, question, evidence=None):
    if evidence is not None:
        if getattr(evidence, "doclens", False):
            from doclens_input import messages
            parts = _page_content_cache.get(("doclens", paths), lambda key: evidence.content(key[1]))
            return messages(parts, question, INSTRUCTION)
        return evidence_generation_messages(question, _page_content_cache.get(paths, evidence.content))
    return [{"role": "user", "content": page_content(paths) +
             [{"type": "text", "text": "Question: " + question}]}]


def extraction_messages(question, response, prompt):
    return [{"role": "user", "content": prompt},
            {"role": "assistant", "content": "\n\nQuestion:{}\nAnalysis:{}\n".format(question, response)}]


def chat(session, base_url, model, key, messages, max_tokens, timeout, thinking,
         temperature=0.0, max_pixels=None, min_pixels=65536, seed=None,
         thinking_token_budget=None, sampling=None):
    payload = {
        "model": model, "messages": messages, "temperature": temperature,
        "max_tokens": max_tokens, "stream": False,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if seed is not None:
        payload["seed"] = seed
    if sampling:
        payload.update(sampling)
    if thinking_token_budget is not None:
        payload["thinking_token_budget"] = thinking_token_budget
    if max_pixels is not None:
        payload["mm_processor_kwargs"] = {"min_pixels": min_pixels, "max_pixels": max_pixels}
    headers = {"Authorization": "Bearer " + key} if key else {}
    started = time.monotonic()
    for attempt in range(3):
        try:
            response = session.post(
                base_url.rstrip("/") + "/chat/completions", json=payload,
                headers=headers, timeout=(10, timeout),
            )
            if response.status_code == 429 or response.status_code >= 500:
                response.raise_for_status()
            if not response.ok:
                raise ValueError(f"HTTP {response.status_code}: {response.text[:2000]}")
            result = response.json()
            choice = result["choices"][0]
            message = choice["message"]
            text = message.get("content") or ""
            return text if text.strip() else "", {"finish_reason": choice.get("finish_reason"),
                          "usage": result.get("usage"), "id": result.get("id"),
                          "model": result.get("model"), "elapsed_seconds": time.monotonic() - started,
                          "reasoning": message.get("reasoning") or message.get("reasoning_content")}
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def require_answer_text(text, info):
    if not text:
        raise ValueError(f"正文为空，finish_reason={info.get('finish_reason')}。")


ANSWER_SAMPLING_TYPES = {
    "temperature": float,
    "top_p": float,
    "top_k": int,
    "min_p": float,
    "presence_penalty": float,
    "repetition_penalty": float,
}


def add_answer_sampling_arguments(parser, *, default_temperature=0.0):
    for name, value_type in ANSWER_SAMPLING_TYPES.items():
        parser.add_argument(
            "--" + name.replace("_", "-"), type=value_type,
            default=default_temperature if name == "temperature" else None,
            help=f"{name} for answer generation.",
        )


def parse_answer_sampling(parser, args):
    settings = {name: value for name in ANSWER_SAMPLING_TYPES
                if (value := getattr(args, name)) is not None}
    if any(not math.isfinite(value) for value in settings.values()):
        parser.error("回答采样参数必须是有限数值。")
    if settings.get("temperature", 0) < 0 or settings.get("top_k", 0) < -1:
        parser.error("--temperature 必须非负；--top-k 必须至少为 -1。")
    if not 0 < settings.get("top_p", 1) <= 1 or not 0 <= settings.get("min_p", 0) <= 1:
        parser.error("--top-p 取值为 (0, 1]；--min-p 取值为 [0, 1]。")
    if not -2 <= settings.get("presence_penalty", 0) <= 2 or settings.get("repetition_penalty", 1) <= 0:
        parser.error("--presence-penalty 取值为 [-2, 2]；--repetition-penalty 必须为正。")
    return settings


def answer_sampling_cli(settings):
    command = []
    for name, value in settings.items():
        command.extend(("--" + name.replace("_", "-"), str(value)))
    return command


def add_thinking_budget_argument(parser):
    parser.add_argument("--thinking-token-budget", type=int,
                        help="回答思考 token 上限，计入 --max-tokens；抽取不使用此参数。")


def validate_thinking_budget(parser, budget, enable_thinking, max_tokens):
    if budget is not None and (not enable_thinking or not 0 <= budget < max_tokens):
        parser.error("--thinking-token-budget 需要 --enable-thinking，且必须为非负整数并小于 --max-tokens。")


def parse_prediction(extracted):
    match = re.search(r"Extracted answer:\s*(.*?)\s*Answer format:", extracted, re.S)
    if not match or not match.group(1).strip():
        raise ValueError("抽取回复缺少 Extracted answer: / Answer format:，请检查 extracted_res。")
    return match.group(1).strip()


def official_score(sample, prediction):
    gt = sample["answer"]
    # 原评分函数对 List 字符串使用 eval；先安全解析，再传入原函数。
    if sample["answer_format"] not in {"Int", "Float", "Str", "None"}:
        if isinstance(gt, str) and gt.startswith("["):
            gt = ast.literal_eval(gt)
        if prediction.startswith("["):
            prediction = ast.literal_eval(prediction)
    return scorer.eval_score(gt, prediction, sample["answer_format"])


def report(records, output):
    # 未完成和接口失败按 0 分计入总体分母，同时单独报告覆盖率，避免虚高。
    rows = [{**s, "score": s.get("score", 0.0),
             "pred": s.get("pred", "Failed to answer")} for s in records]
    complete = sum(s.get("status") == "complete" for s in records)
    errors = sum(s.get("status") == "error" for s in records)
    not_answered = sum(s.get("status") == "not_answered" for s in records)
    settled = complete + errors + not_answered
    acc, f1 = scorer.eval_acc_and_f1(rows) if settled else (None, None)
    summary = {
        "total": len(records), "complete": complete, "errors": errors,
        "pending": len(records) - settled,
        "accuracy_with_incomplete_as_zero": acc, "f1_with_incomplete_as_zero": f1,
        "accuracy_percent": 100 * acc if acc is not None else None,
        "f1_percent": 100 * f1 if f1 is not None else None,
        "evaluation_complete": bool(records) and complete == len(records),
        "truncated_inputs": sum(bool(s.get("input_truncation", {}).get("applied")) for s in records),
        "truncated_answers": sum(s.get("generation", {}).get("finish_reason") == "length"
                                 for s in records),
    }
    if not_answered:
        summary["not_answered"] = not_answered
    save_json(output.with_suffix(".summary.json"), summary)
    report_path = output.with_suffix(".txt")
    if not settled:
        message = f"未评测。{len(records)} 题待完成，暂无可用 ACC / F1。"
        report_path.write_text(message + "\n", encoding="utf-8")
        print(message, flush=True)
        return
    report_rows = copy.deepcopy(rows)
    for row in report_rows:
        for field in ("evidence_pages", "evidence_sources"):
            if not isinstance(row[field], str):
                row[field] = repr(row[field])
    scorer.show_results(report_rows, show_path=str(report_path))
    report_path.write_text(
        f"Coverage: {complete}/{len(records)} complete; {errors} errors"
        + (f"; {not_answered} not answered. " if not_answered else ". ") +
        "Incomplete/error samples count as zero.\n" + report_path.read_text(), encoding="utf-8",
    )
    print(f"完成 {complete}/{len(records)}，失败 {errors}；ACC={acc:.4f}，F1={f1:.4f}")
    if settled == len(records) and not_answered and not errors:
        print(f"评测已结束。{not_answered} 题未作答，计 0 分。")
    elif complete != len(records):
        print("这是未完成的评测：失败和未完成题目按 0 分计入；重跑相同命令可以继续。")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/mmlongbench/samples.json")
    parser.add_argument("--images-dir", type=Path, default=ROOT / "data/mmlongbench/images_1024")
    parser.add_argument("--doclens-input", action="store_true",
                        help="Group each gold page as screenshot, Markdown and crops")
    parser.add_argument("--evidence-ocr-crops", action="store_true",
                        help="For explicit evidence pages, append OCR blocks and available crops using Reasoner's renderer")
    parser.add_argument("--agent-reasoner-v2", action="store_true",
                        help="Run the Agent Reasoner and short-answer scoring on the selected evidence")
    parser.add_argument("--candidate-prompt", type=Path, help="Candidate-first extraction prompt for Agent Reasoner")
    parser.add_argument("--reasoner-prompt", type=Path, help="Replace the system prompt in Agent Reasoner mode")
    parser.add_argument("--blocks", type=Path)
    parser.add_argument("--crop-root", type=Path)
    parser.add_argument("--output", type=Path,
                        help="默认按思考开关区分结果文件，避免混用两种评测设置。")
    parser.add_argument("--base-url", default=os.getenv("QWEN_BASE_URL", "http://127.0.0.1:8037/v1"))
    parser.add_argument("--model", default=os.getenv("QWEN_MODEL", "qwen35-mmlongbench"))
    parser.add_argument("--extractor-base-url", default=os.getenv("EXTRACTOR_BASE_URL") or os.getenv("CITEAGENT_EVALUATOR_BASE_URL"))
    parser.add_argument("--extractor-model", default=os.getenv("EXTRACTOR_MODEL") or os.getenv("CITEAGENT_EVALUATOR_MODEL"))
    parser.add_argument("--stage", choices=("all", "predict", "score"), default="all")
    parser.add_argument("--limit", type=int, default=0, help="前 N 题；0 为全部。扩大 limit 可以续跑。")
    parser.add_argument("--concurrency", type=int, default=1, help="同时处理的题目数；服务端决定实际推理 batch。")
    parser.add_argument("--num-shards", type=int, default=1, help="按原始题号取模分片，配合独立 output 使用。")
    parser.add_argument("--shard-index", type=int, default=0, help="分片编号，从 0 开始。")
    parser.add_argument("--shard-strategy", choices=("sample", "document"), default="sample")
    parser.add_argument("--document-scheduling", action=argparse.BooleanOptionalAction, default=True,
                        help="关闭后在当前分片内按题并发，不等待PDF预热或窗口。")
    parser.add_argument("--document-warmup", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--document-window", type=int, default=1,
                        help="每卡活跃PDF上限；1保留逐PDF模式，>1启用滚动推理/提取流水线。")
    parser.add_argument("--warmup-concurrency", type=int, default=2)
    parser.add_argument("--extraction-concurrency", type=int, default=2,
                        help="滚动模式提取上限，仍计入concurrency总额度。")
    parser.add_argument("--document-token-budget", type=int, default=350000,
                        help="活跃PDF估计前缀token总预算；0不限制，超预算单文档仍可进入。")
    parser.add_argument("--page-content-cache-mb", type=int, default=512,
                        help="客户端已编码页图缓存上限MiB，不是GPU缓存。")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--extract-max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=900)
    add_answer_sampling_arguments(parser)
    parser.add_argument("--extract-temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-invariant", action=argparse.BooleanOptionalAction, default=False,
                        help="记录所连接服务的batch invariance设置；独立调用时需自行配置服务。")
    parser.add_argument("--max-pixels", type=int, default=262144,
                        help="每页视觉预处理的最大像素数；默认约 512x512，保留所有页面。")
    parser.add_argument("--native-resolution", action="store_true",
                        help="检查 max-pixels 足以保留源页图分辨率，只允许模型要求的 32 像素对齐。")
    parser.add_argument("--max-model-len", type=int,
                        help="与服务一致；原分辨率模式预检查上下文，是否截页由truncate-long-documents控制。")
    parser.add_argument("--truncate-long-documents", action=argparse.BooleanOptionalAction, default=False,
                        help="按整页边界保留文档前部，不缩图；记录截断信息")
    parser.add_argument("--input-token-limit", type=int, default=260000)
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=False,
                        help="与归档脚本一致，回答默认关闭思考；--enable-thinking 可开启。抽取固定关闭思考。")
    add_thinking_budget_argument(parser)
    parser.add_argument("--dry-run", action="store_true", help="仅检查题目和所有页图，不调用 API、不写结果。")
    args = parser.parse_args(argv)
    if args.candidate_prompt:
        if not args.agent_reasoner_v2:
            parser.error("--candidate-prompt requires --agent-reasoner-v2")
        args.candidate_prompt = args.candidate_prompt.resolve()
    if args.reasoner_prompt and not args.agent_reasoner_v2:
        parser.error("--reasoner-prompt requires --agent-reasoner-v2")
    generation_sampling = parse_answer_sampling(parser, args)
    validate_thinking_budget(parser, args.thinking_token_budget, args.enable_thinking, args.max_tokens)
    if args.doclens_input and (not args.evidence_ocr_crops or args.agent_reasoner_v2):
        parser.error("--doclens-input requires direct OCR/crop evaluation")
    if args.agent_reasoner_v2 and (not args.evidence_ocr_crops or not args.native_resolution or
                                  args.stage != "all" or args.enable_thinking or
                                  generation_sampling != {"temperature": 0.0} or args.extract_temperature != 0):
        parser.error("Agent Reasoner v2 requires native OCR/crop evidence, stage all, and greedy no-thinking.")
    if args.output is None:
        filename = "qwen35_direct.json" if args.enable_thinking else "qwen35_direct_no_thinking.json"
        if args.native_resolution:
            filename = filename.replace(".json", "_native.json")
        if args.evidence_ocr_crops:
            filename = filename.replace(".json", "_gold_ocr_crops.json")
        if args.agent_reasoner_v2:
            filename = filename.replace(".json", "_agent_reasoner_v2.json")
        if args.thinking_token_budget is not None:
            filename = filename.replace(".json", f"_budget{args.thinking_token_budget}.json")
        if args.num_shards > 1:
            filename = filename.replace(".json", f".shard{args.shard_index}.json")
        args.output = WORKDIR / "output/mmlongbench" / filename
    if (args.limit < 0 or args.concurrency <= 0 or args.max_tokens <= 0
            or args.extract_max_tokens <= 0 or args.timeout <= 0
            or not math.isfinite(args.extract_temperature) or args.extract_temperature < 0
            or args.seed < 0 or args.max_pixels < 65536
            or min(args.document_window, args.warmup_concurrency, args.extraction_concurrency) < 1
            or min(args.document_token_budget, args.page_content_cache_mb) < 0):
        parser.error("limit/temperature 必须非负；并发、token 预算、timeout 必须为正；max-pixels 至少 65536。")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("num-shards 必须为正，且 0 <= shard-index < num-shards。")
    if args.max_model_len is not None and args.max_model_len <= args.max_tokens:
        parser.error("max-model-len 必须大于 max-tokens。")
    if args.truncate_long_documents and (not args.native_resolution or args.max_model_len is None):
        parser.error("前缀截断需要--native-resolution和--max-model-len")
    if args.input_token_limit <= 0:
        parser.error("input-token-limit必须为正")
    args.extractor_base_url = args.extractor_base_url or args.base_url
    args.extractor_model = args.extractor_model or args.model
    input_bytes = args.input.read_bytes()
    samples = json.loads(input_bytes)
    owners = shard_assignments(samples, args.num_shards, args.shard_strategy)
    selected_pairs = [(i, s) for i, s in enumerate(samples[:args.limit] if args.limit else samples)
                      if owners[i] == args.shard_index]
    selected = [s for _, s in selected_pairs]
    if not selected:
        parser.error("样本为空。")
    for sample in selected:
        for field in ("doc_id", "question", "answer", "answer_format", "evidence_pages", "evidence_sources", "doc_type"):
            if field not in sample:
                parser.error(f"样本缺少字段：{field}")
    evidence = None
    if args.stage != "score":
        documents = {s["doc_id"] for s in selected}
        page_sets = sample_page_sets(args.images_dir, selected)
        try:
            all_selected = [s for i, s in enumerate(samples) if owners[i] == args.shard_index]
            evidence = evidence_inputs(args, all_selected, sample_page_sets(args.images_dir, all_selected)) \
                if args.evidence_ocr_crops else None
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        image_sets = [evidence.image_paths(paths) for paths in page_sets] if evidence else page_sets
        counts = [len(paths) for paths in set(page_sets)]
        print(f"数据检查：{len(selected)} 题 / {len(documents)} 份文档；"
              f"单题最多输入 {max(counts)} 页。前缀截断={args.truncate_long_documents}。")
        print(f"页图目录：{args.images_dir.resolve()}")
        print(f"回答服务：{args.model} @ {args.base_url}；thinking={args.enable_thinking}；"
              f"每图 max_pixels={args.max_pixels}。服务端需允许至少 {max(map(len, image_sets))} 张图片。")
        if evidence:
            mode = "Agent Reasoner v2" if args.agent_reasoner_v2 else "原 e2e 提示词"
            print(f"输入模式：证据整页图 + 仅这些页的OCR和可用crop，使用{mode}。")
        print("不发送标准答案；" +
              ("超长输入仅保留可容纳的整页前缀。" if args.truncate_long_documents else "保留选定页图，超限记失败。"))
        if args.num_shards > 1:
            print(f"分片 {args.shard_index}/{args.num_shards}：{len(selected)} 题，保留原始题号。")
        if args.native_resolution:
            infos = {paths: input_image_info(paths, evidence, args.max_pixels) for paths in set(page_sets)}
            largest = max(info[1] for info in infos.values())
            if largest > args.max_pixels:
                parser.error(f"max-pixels={args.max_pixels} 会缩图：需要至少 {largest}；请提高上限。")
            oversized = {paths for paths, (tokens, _) in infos.items()
                         if args.max_model_len and tokens + args.max_tokens >= args.max_model_len}
            print(f"原分辨率检查通过：最大对齐面积 {largest} 像素；仅做 32 像素对齐。")
            if oversized:
                print(f"明确超出上下文：{sum(paths in oversized for paths in page_sets)} 题；" +
                      ("将保留整页前缀并记录截断。" if args.truncate_long_documents else "保留全部页，超限记失败。"))
    if args.dry_run:
        return 0

    global _page_content_cache
    _page_content_cache = PageContentCache(args.document_window, args.page_content_cache_mb * 1024**2)

    prompt = EXTRACTION_PROMPT_PATH.read_text(encoding="utf-8")
    generation_config = {"base_url": args.base_url.rstrip("/"), "model": args.model,
                         "images_dir": str(args.images_dir.resolve()), "max_tokens": args.max_tokens,
                         "enable_thinking": args.enable_thinking, "instruction": INSTRUCTION,
                         **generation_sampling, "seed": args.seed,
                         "batch_invariant": args.batch_invariant,
                         "min_pixels": 65536, "max_pixels": args.max_pixels}
    if args.thinking_token_budget is not None:
        generation_config["thinking_token_budget"] = args.thinking_token_budget
    if args.native_resolution:
        generation_config.update(min_pixels=1024, native_resolution=True,
                                 spatial_factor=32, max_model_len=args.max_model_len)
    if evidence:
        generation_config["evidence_content"] = evidence.metadata
    if args.truncate_long_documents:
        generation_config["input_truncation"] = {
            "policy": "whole-page-prefix-v1", "input_token_limit": args.input_token_limit,
            "context_limit": args.max_model_len, "output_token_budget": args.max_tokens}
    extraction_config = {"base_url": args.extractor_base_url.rstrip("/"), "model": args.extractor_model,
                         "max_tokens": args.extract_max_tokens, "enable_thinking": False,
                         "temperature": args.extract_temperature, "seed": args.seed,
                         "batch_invariant": args.batch_invariant,
                         "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
    if args.agent_reasoner_v2:
        from agent_reasoner_eval import configuration as reasoner_configuration, evaluate as evaluate_reasoner, protocol
        reasoner_config = reasoner_configuration(args)
        prompt_path = args.reasoner_prompt.resolve() if args.reasoner_prompt else None
        reasoner_protocol = protocol(prompt_path, args.candidate_prompt)
        candidate_prompt = args.candidate_prompt.read_text(encoding="utf-8") if args.candidate_prompt else None
        reasoner_prompt = prompt_path.read_text(encoding="utf-8") if prompt_path else None
        generation_config["instruction"] = "Agent Reasoner v2"
        generation_config["agent_reasoner_protocol"] = reasoner_protocol
        extraction_config["prompt_sha256"] = reasoner_protocol["candidate_first" if candidate_prompt else "extract.txt"]
    metadata_path = args.output.with_suffix(".meta.json")
    metadata = {"input_sha256": hashlib.sha256(input_bytes).hexdigest(),
                "generation": generation_config, "extraction": None}
    partition = partition_metadata(args.num_shards, args.shard_index, args.shard_strategy)
    if partition is not None:
        metadata["partition"] = partition
    previous = {}
    if args.output.exists():
        if not metadata_path.exists():
            parser.error("已有结果缺少 .meta.json 配置记录，请换一个 output 路径。")
        old_meta = json.loads(metadata_path.read_text())
        if old_meta["input_sha256"] != metadata["input_sha256"]:
            parser.error("输入数据与已有结果不同，请换一个 output 路径。")
        if old_meta.get("partition") != metadata.get("partition"):
            parser.error("分片设置与已有结果不同，请换一个 output 路径。")
        old_generation = old_meta["generation"]
        if args.stage != "score":
            # 不截断时允许容量变化后复用完整答案；截断时容量会改变输入，须一致。
            old_comparable = {k: v for k, v in old_generation.items() if k != "max_model_len" or args.truncate_long_documents}
            new_comparable = {k: v for k, v in generation_config.items() if k != "max_model_len" or args.truncate_long_documents}
            if old_comparable != new_comparable:
                parser.error("生成配置与已有结果不同，请换一个 output 路径。")
        if args.stage != "predict" and old_meta["extraction"] not in (None, extraction_config):
            parser.error("抽取配置与已有结果不同，请换一个 output 路径。")
        metadata = old_meta
        previous = {s["_sample_index"]: s for s in json.loads(args.output.read_text())}
        if args.native_resolution:
            for sample in previous.values():
                if sample.get("response") and isinstance(sample.get("generation"), dict):
                    sample["generation"].setdefault("context_limit", old_generation.get("max_model_len"))
        if args.stage != "score" and old_generation != generation_config:
            history = metadata.setdefault("generation_history", [copy.deepcopy(old_generation)])
            history.append(copy.deepcopy(generation_config))
            metadata["generation"] = generation_config
    if args.stage != "predict":
        metadata["extraction"] = extraction_config
    records = [previous.get(i, {**s, "_sample_index": i, "status": "pending"})
               for i, s in selected_pairs]
    if not set(previous).issubset({i for i, _ in selected_pairs}):
        parser.error("选择范围不包含已有结果；请沿用或扩大 limit，避免丢失已有结果。")
    if args.stage == "score" and not any(s.get("response") for s in records):
        parser.error("没有可评分的 response；请先用 --stage predict 或 --stage all 生成回答。")

    key = ""
    if args.stage != "score":
        key = os.getenv("QWEN_API_KEY") or os.getenv("API_KEY") or ""
    extractor_key = ""
    if args.stage != "predict":
        extractor_key = os.getenv("EXTRACTOR_API_KEY") or os.getenv("CITEAGENT_EVALUATOR_API_KEY", "")
        if not extractor_key and args.extractor_base_url.rstrip("/") == args.base_url.rstrip("/"):
            extractor_key = key or os.getenv("QWEN_API_KEY") or os.getenv("API_KEY") or ""
        print(f"短答案抽取模型：{args.extractor_model} @ {args.extractor_base_url}")
    metadata["concurrency"] = args.concurrency
    metadata["document_warmup"] = args.document_warmup
    metadata["document_scheduler"] = {name: getattr(args, name) for name in (
        "document_scheduling", "document_window", "warmup_concurrency", "extraction_concurrency",
        "document_token_budget", "page_content_cache_mb")}
    save_json(metadata_path, metadata)
    save_json(args.output, records)
    io_lock = threading.Lock()
    stopping = threading.Event()
    thinking_kwargs = ({"thinking_token_budget": args.thinking_token_budget}
                       if args.thinking_token_budget is not None else {})

    def process(original, generation_only=False):
        if stopping.is_set():
            return
        sample = dict(original)
        session = requests.Session()
        session.trust_env = False

        def commit():
            # 线程在各自副本中处理；更新共享结果和写文件必须在同一把锁内完成。
            with io_lock:
                original.update(sample)
                for field in ("error", "score", "pred", "response", "reasoner_parse_route", "reasoner_failure_code"):
                    if field not in sample:
                        original.pop(field, None)
                save_json(args.output, records)

        try:
            sample.pop("error", None)
            sample.pop("score", None)
            if args.agent_reasoner_v2:
                paths = select_input_pages(page_paths(args.images_dir, sample["doc_id"]), sample)
                evaluate_reasoner(sample, args, reasoner_config, evidence, paths, commit,
                                  extract=not generation_only and not stopping.is_set(), prompt=reasoner_prompt,
                                  candidate_prompt=candidate_prompt)
                return
            if not sample.get("response"):
                all_paths = select_input_pages(page_paths(args.images_dir, sample["doc_id"]), sample)
                paths = all_paths
                if evidence:
                    sample['generation_input'] = evidence.describe(paths)
                truncation = None
                if args.truncate_long_documents:
                    paths, truncation = prefix_pages(all_paths, sample["question"], args.max_model_len,
                                                      args.max_tokens, args.input_token_limit)
                    sample["input_truncation"] = truncation
                if args.native_resolution:
                    tokens, _ = input_image_info(paths, evidence, args.max_pixels)
                    sample.update(page_count=len(paths), original_page_count=len(all_paths),
                                  estimated_visual_tokens=tokens)
                    if not args.truncate_long_documents and args.max_model_len and tokens + args.max_tokens >= args.max_model_len:
                        raise ValueError(f"原分辨率上下文超限：视觉约{tokens}+输出{args.max_tokens} >= {args.max_model_len}")
                while True:
                    try:
                        text, info = chat(session, args.base_url, args.model, key,
                                          generation_messages(paths, sample["question"], evidence),
                                          args.max_tokens, args.timeout, args.enable_thinking,
                                          sampling=generation_sampling, max_pixels=args.max_pixels,
                                          min_pixels=1024 if args.native_resolution else 65536,
                                          seed=args.seed, **thinking_kwargs)
                        actual = (info.get("usage") or {}).get("prompt_tokens")
                        if truncation and isinstance(actual, int) and actual > truncation["input_token_limit"]:
                            truncation.setdefault("discarded_generations", []).append({
                                "usage": info.get("usage"), "elapsed_seconds": info.get("elapsed_seconds")})
                            raise InputBudgetExceeded(f"Actual prompt {actual} exceeds input budget {truncation['input_token_limit']}")
                        break
                    except ValueError as exc:
                        if (not truncation or not (context_overflow(exc) or isinstance(exc, InputBudgetExceeded)) or len(paths) <= 1 or
                            truncation["context_retries"] >= 8):
                            raise
                        paths = paths[:-1]
                        truncation.update(applied=True, kept_pages=len(paths),
                                          dropped_pages=len(all_paths)-len(paths),
                                          kept_page_indices=[page_index(path) for path in paths],
                                          estimated_visual_tokens=native_page_info(paths)[0],
                                          estimated_prompt_tokens_with_reserve=(native_page_info(paths)[0] + 16*len(paths) + truncation["text_template_token_reserve"]),
                                          context_retries=truncation["context_retries"]+1)
                        truncation.setdefault("context_errors", []).append(str(exc)[:1000])
                if truncation:
                    truncation["actual_prompt_tokens"] = (info.get("usage") or {}).get("prompt_tokens")
                if args.native_resolution:
                    info["context_limit"] = args.max_model_len
                sample.update(response=text, generation=info, page_count=len(paths), status="predicted")
                require_answer_text(text, info)
                if args.native_resolution:
                    sample["estimated_visual_tokens"] = input_image_info(paths, evidence, args.max_pixels)[0]
                commit()  # 抽取失败时保留已生成的回答。
            if args.stage == "predict" or generation_only or stopping.is_set():
                sample["status"] = "predicted"
                return
            extracted, info = chat(
                session, args.extractor_base_url, args.extractor_model, extractor_key,
                extraction_messages(sample["question"], sample["response"], prompt),
                args.extract_max_tokens, args.timeout, False,
                temperature=args.extract_temperature, seed=args.seed,
            )
            sample.update(extracted_res=extracted, extraction=info)
            require_answer_text(extracted, info)
            pred = parse_prediction(extracted)
            score = official_score(sample, pred)
            sample.update(pred=pred, score=score, status="complete")
        except Exception as exc:
            sample.update(status="error", error=f"{type(exc).__name__}: {exc}")
            sample.pop("score", None)
            sample.pop("pred", None)
            tqdm.write(f"[失败] #{sample['_sample_index']} {sample['doc_id']}: {sample['error']}")
        finally:
            session.close()
            commit()

    todo = [s for s in records if s.get("status") not in {"complete", "not_answered"}
            and not (args.stage == "score" and not s.get("response"))
            and not (args.stage == "predict" and s.get("response"))]
    print(f"本次待处理 {len(todo)} 题，客户端并发={args.concurrency}。")
    pool = ThreadPoolExecutor(max_workers=args.concurrency)
    futures = []
    started = time.monotonic()

    def document_cost(doc, rows):
        paths = page_paths(args.images_dir, doc)
        page_sets = (select_input_pages(paths, row) for row in rows)
        cost = max(input_image_info(selected, evidence, args.max_pixels)[0] +
                   16 * len(evidence.image_paths(selected) if evidence else selected) + 512 +
                   (evidence.text_bytes(selected) if evidence else 0) +
                   len((INSTRUCTION + "\nQuestion: " + row["question"]).encode("utf-8"))
                   for row, selected in zip(rows, page_sets))
        return min(cost, args.input_token_limit, args.max_model_len - args.max_tokens) \
            if args.truncate_long_documents else cost

    try:
        with tqdm(total=len(todo), desc=args.stage, unit="题") as bar:
            schedule_documents = args.shard_strategy == "document" and args.document_scheduling
            if schedule_documents and args.document_window > 1:
                print(f"滚动PDF上限={args.document_window}；冷请求上限={args.warmup_concurrency}；"
                      f"提取上限={args.extraction_concurrency}；总请求上限={args.concurrency}；"
                      f"前缀token预算={args.document_token_budget}。", flush=True)
                run_document_pipeline(
                    todo, pool, lambda row: process(row, generation_only=True),
                    None if args.stage == "predict" else process,
                    concurrency=args.concurrency, document_window=args.document_window,
                    warmup_concurrency=args.warmup_concurrency,
                    extraction_concurrency=args.extraction_concurrency,
                    token_budget=args.document_token_budget, document_cost=document_cost,
                    warmup=args.document_warmup, stopping=stopping,
                    completed=lambda row: bar.update())
            elif schedule_documents:
                groups = {}
                for sample in todo:
                    groups.setdefault(sample["doc_id"], []).append(sample)
                for group in groups.values():
                    # Do not submit the next PDF until this one drains. Finish
                    # one cold request before siblings can look up its prefix.
                    remaining = group
                    if args.document_warmup and args.stage != "score":
                        # On resume, a saved answer only needs extraction and
                        # cannot warm a newly started engine's image prefix.
                        first = next((s for s in group if not s.get("response")), group[0])
                        process(first)
                        bar.update()
                        remaining = [s for s in group if s is not first]
                    futures = [pool.submit(process, sample) for sample in remaining]
                    for future in as_completed(futures):
                        future.result()
                        bar.update()
            else:
                futures = [pool.submit(process, sample) for sample in todo]
                for future in as_completed(futures):
                    future.result()
                    bar.update()
    except BaseException:
        stopping.set()
        for future in futures:
            future.cancel()
        print("正在停止提交新题目，等待进行中的请求结束并保存结果……", flush=True)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        save_json(args.output, records)
        if args.stage != "predict":
            report(records, args.output)
    elapsed = time.monotonic() - started
    print(f"本次耗时 {elapsed:.1f}s，处理 {len(todo)} 题；吞吐 {len(todo) / max(elapsed, 0.001):.3f} 题/s。")
    print(f"结果：{args.output}")
    if args.stage == "predict":
        return int(any(not s.get("response") for s in records))
    return int(any(s.get("status") not in {"complete", "not_answered"} for s in records))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n已中断；进度已保存，重跑相同命令可续跑。", file=sys.stderr)
        raise SystemExit(130)
