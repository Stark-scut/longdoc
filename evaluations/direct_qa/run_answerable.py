#!/usr/bin/env python3
"""Run Direct QA on an Agent run's answerable questions and compare category ACC."""

import argparse
import ast
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import run_replicas
from run_replicas import evaluation


ROOT = run_replicas.WORKDIR
IDENTITY = ("doc_id", "question", "answer", "answer_format", "evidence_sources")
SOURCES = {
    "TXT": "Pure-text (Plain-text)",
    "LAY": "Generalized-text (Layout)",
    "CHA": "Chart",
    "TAB": "Table",
    "FIG": "Figure",
}
PAGE_IMAGE = re.compile(r"page_index=(\d+) full page image:")


def answerable_cases(agent_dir):
    path = agent_dir / "snapshot/inputs/cases.json"
    cases = []
    for case in json.loads(path.read_text()):
        if case["answer"] != "Not answerable":
            case["benchmark_sample_index"] = case.pop("_sample_index")
            cases.append(case)
    if not cases or len({c["benchmark_sample_index"] for c in cases}) != len(cases):
        raise ValueError(f"Empty selection or duplicate question IDs in {path}")
    return cases


def gold_evidence_cases(cases, agent_dir, *, label="GT-only input"):
    inventory = json.loads((agent_dir / "snapshot/inputs/assets.json").read_text())
    physical_pages = {doc: {asset["page"] for asset in items if asset["kind"] == "page"}
                      for doc, items in inventory.items()}
    selected = []
    excluded = {"empty": [], "out_of_bounds": []}
    for case in cases:
        value = case["evidence_pages"]
        gold = {page - 1 for page in (ast.literal_eval(value) if isinstance(value, str) else value)}
        if gold and gold <= physical_pages[Path(case["doc_id"]).name.removesuffix(".pdf")]:
            selected.append(dict(case, input_page_indices=sorted(gold)))
        else:
            excluded["out_of_bounds" if gold else "empty"].append(case["benchmark_sample_index"])
    if not selected:
        raise ValueError("No answerable questions have valid gold evidence pages")
    print(f"{label}: {len(selected)}/{len(cases)} answerable questions; excluded original IDs "
          f"{json.dumps(excluded)}", flush=True)
    return selected


def reasoner_evidence_cases(cases, agent_dir, run_config):
    from evidence_input import evidence_parts, fingerprint

    if run_config["schema"] != 3:
        raise ValueError("Reasoner replay requires schema 3 evidence-memory traces")
    valid = gold_evidence_cases(cases, agent_dir, label="Valid annotated evidence")
    rows = json.loads((agent_dir / "merged.json").read_text())
    by_index = {row["_sample_index"]: row for row in rows}
    if len(by_index) != len(rows) or len(rows) != run_config["total"]:
        raise ValueError("Agent merged results must cover the frozen question set")

    selected = []
    for case in valid:
        index = case["benchmark_sample_index"]
        row = by_index[index]
        if (any(row.get(key) != case[key] for key in IDENTITY) or
                row.get("input_fingerprint", run_config["fingerprint"]) != run_config["fingerprint"]):
            raise ValueError(f"Agent result differs from the frozen input for benchmark sample {index}")
        gold = set(case["input_page_indices"])
        if not row.get("agent_trace"):
            if row.get("execution_status") or row.get("read_pages") or row.get("evidence_memory"):
                raise ValueError(f"Missing Agent trace for benchmark sample {index}")
            continue
        trace = agent_dir / "samples" / f"sample_{index:04d}" / Path(row["agent_trace"]).name
        source = None
        with trace.open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if event["event"] != "llm_request" or event["role"] != "reasoner":
                    continue
                # Correction attempts append messages after this original user message.
                message = event["body"]["messages"][1]
                question, *parts = message["content"]
                if message["role"] != "user" or question.get("text") != "Question: " + case["question"]:
                    raise ValueError(f"Reasoner question differs from benchmark sample {index}: {trace}")
                pages = []
                for part, following in zip(parts, parts[1:]):
                    match = PAGE_IMAGE.fullmatch(part.get("text", ""))
                    if match and following["type"] == "image_url":
                        pages.append(int(match[1]))
                if not pages or pages != sorted(set(pages)):
                    raise ValueError(f"Invalid physical page order in Reasoner request: {trace} #{event['sequence']}")
                if not gold.issubset(pages):
                    continue
                round_number = event["round"]
                digest = fingerprint(evidence_parts(parts))
                if source and source["round"] == round_number:
                    if source["evidence_sha256"] != digest:
                        raise ValueError(f"Reasoner retry changed evidence: {trace} #{event['sequence']}")
                    continue
                source = {"trace": str(trace.relative_to(agent_dir)), "sequence": event["sequence"],
                          "round": round_number, "evidence_sha256": digest}
                input_pages = pages
        if source:
            selected.append(dict(case, input_page_indices=input_pages, reasoner_request=source))
    if not selected:
        raise ValueError("No answerable questions sent all annotated pages to Reasoner")
    print(f"Reasoner replay: {len(selected)}/{len(valid)} valid answerable questions; "
          f"original Agent full score: {sum(by_index[c['benchmark_sample_index']]['score'] == 1 for c in selected)}"
          f"/{len(selected)}", flush=True)
    return selected


def thinking_limit_cases(cases, source):
    by_index = {case["benchmark_sample_index"]: case for case in cases}
    selected = set()
    for row in json.loads(source.read_text()):
        if row.get("status") != "error" or (row.get("response") or "").strip():
            continue
        finish = (row.get("generation") or {}).get("finish_reason")
        if finish != "length" and "正文为空，finish_reason=length" not in (row.get("error") or ""):
            continue
        index = row["benchmark_sample_index"]
        case = by_index.get(index)
        if (case is None or index in selected or
                any(row.get(key) != case.get(key) for key in (*IDENTITY, "input_page_indices"))):
            raise ValueError(f"Previous result has a duplicate or mismatched question: {index}")
        selected.add(index)
    if not selected:
        raise ValueError(f"No empty answers terminated by the output limit in {source}")
    print(f"Output-limit retries: {len(selected)}/{len(cases)} questions from {source}", flush=True)
    return [case for case in cases if case["benchmark_sample_index"] in selected]


def compare(cases, agent_dir, output_dir):
    agent_rows = json.loads((agent_dir / "merged.json").read_text())
    agents = {row["_sample_index"]: row for row in agent_rows}
    direct = json.loads((output_dir / "merged.json").read_text())
    if len(agents) != len(agent_rows) or not 0 < len(direct) <= len(cases):
        raise ValueError("Invalid Agent or Direct QA result coverage")

    groups = {name: [] for name in ("ALL", *SOURCES, "SIN", "MUL")}
    for index, (case, row) in enumerate(zip(cases, direct)):
        original_index = case["benchmark_sample_index"]
        agent = agents.get(original_index, {})
        if (row["_sample_index"] != index or
                any(row.get(k) != v for k, v in case.items()) or
                any(agent.get(k) != case[k] for k in IDENTITY)):
            raise ValueError(f"Question or annotation mismatch for benchmark sample {original_index}")

        scores = (row["score"] if row["status"] == "complete" else 0.0, agent["score"])
        sources = case["evidence_sources"]
        pages = case["evidence_pages"]
        sources = ast.literal_eval(sources) if isinstance(sources, str) else sources
        pages = ast.literal_eval(pages) if isinstance(pages, str) else pages
        groups["ALL"].append(scores)
        groups["SIN" if len(pages) == 1 else "MUL"].append(scores)
        for name, source in SOURCES.items():
            if source in sources:
                groups[name].append(scores)

    completed = sum(r["status"] == "complete" for r in direct)
    errors = sum(r["status"] == "error" for r in direct)
    truncated = sum(bool(r.get("input_truncation", {}).get("applied")) for r in direct)
    lines = [
        f"Agent baseline: {agent_dir}",
        f"Answerable coverage: {len(direct)}/{len(cases)} selected; "
        f"Direct QA completed {completed}, errors {errors}, "
        f"pending {len(direct) - completed - errors}, truncated inputs {truncated}.",
        "Failed and pending questions count as zero. Evidence categories use benchmark labels.",
        "",
        "| Category | Questions | e2e ACC | Agent ACC | e2e - Agent (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, pairs in groups.items():
        size = len(pairs)
        if size:
            e2e = 100 * sum(pair[0] for pair in pairs) / size
            agent = 100 * sum(pair[1] for pair in pairs) / size
            lines.append(f"| {name} | {size} | {e2e:.2f}% | {agent:.2f}% | {e2e-agent:+.2f} |")
        else:
            lines.append(f"| {name} | 0 | — | — | — |")
    if "reasoner_request" in cases[0]:
        pairs = groups["ALL"]
        lines.append("")
        for column, label in enumerate(("e2e", "Agent")):
            full = sum(pair[column] == 1 for pair in pairs)
            lines.append(f"{label} official full score: {full}/{len(pairs)} ({100 * full / len(pairs):.2f}%)")
        lines.append(f"Full-score gains: {sum(e2e == 1 and agent < 1 for e2e, agent in pairs)}; "
                     f"full-score losses: {sum(e2e < 1 and agent == 1 for e2e, agent in pairs)}")
    report = "\n".join(lines)
    (output_dir / "comparison.txt").write_text(report + "\n", encoding="utf-8")
    print(report, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-dir", type=Path, default=ROOT / "output/agent/a100_4gpu_tp1_status_c4_mm3")
    parser.add_argument("--output-dir", type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--gold-evidence-only", action="store_true", help="Send only valid annotated evidence page images")
    inputs.add_argument("--gold-evidence-ocr-crops", action="store_true",
                        help="Send gold evidence pages plus their OCR and available crops, with the original e2e prompt")
    inputs.add_argument("--reasoner-evidence-ocr-crops", action="store_true",
                        help="Replay the actual evidence from requests that sent all annotated pages to Reasoner")
    parser.add_argument("--gpu-ids", default=os.getenv("GPU_IDS", "0,1,2"))
    parser.add_argument("--ports", help="Optional comma-separated vLLM ports, one per GPU.")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--document-scheduling", action=argparse.BooleanOptionalAction, default=True,
                        help="Use --no-document-scheduling to dispatch questions independently within each GPU shard.")
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable thinking for answer generation. Extraction stays off.")
    evaluation.add_thinking_budget_argument(parser)
    evaluation.add_answer_sampling_arguments(parser, default_temperature=None)
    parser.add_argument("--max-tokens", type=int, help="Total output tokens for answer generation, including thinking.")
    parser.add_argument("--retry-thinking-limit-from", type=Path, metavar="MERGED_JSON",
                        help="Re-evaluate only questions with an empty answer at the prior output limit.")
    parser.add_argument("--limit", type=int, default=0, help="Smoke test on the first N answerable questions")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--images-dir", type=Path)
    parser.add_argument("--blocks", type=Path, help="OCR JSONL; defaults to the Agent run's blocks")
    parser.add_argument("--crop-root", type=Path, help="Defaults to the Agent run's crop_root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--compare-only", action="store_true")
    args = parser.parse_args(argv)
    generation_sampling = evaluation.parse_answer_sampling(parser, args)
    if args.retry_thinking_limit_from and not args.enable_thinking:
        parser.error("--retry-thinking-limit-from requires --enable-thinking.")
    agent_dir = args.agent_dir.resolve()
    gold = args.gold_evidence_only or args.gold_evidence_ocr_crops
    replay = args.reasoner_evidence_ocr_crops
    name = "qwen35_a100_answerable_gold" if gold else "qwen35_a100_answerable"
    if args.gold_evidence_ocr_crops:
        name += "_ocr_crops"
    if replay:
        name = "qwen35_a100_reasoner_evidence_ocr_crops"
    if args.enable_thinking:
        name += "_thinking"
    if args.thinking_token_budget is not None:
        name += f"_budget{args.thinking_token_budget}"
    if args.retry_thinking_limit_from:
        name += "_retry_length"
    output_dir = (args.output_dir or ROOT / "output/mmlongbench" / name).resolve()
    if output_dir == agent_dir or agent_dir in output_dir.parents:
        parser.error("Use an output directory outside the Agent run")

    try:
        cases = answerable_cases(agent_dir)
        if gold:
            cases = gold_evidence_cases(cases, agent_dir)
        config_path = agent_dir / "run_config.json"
        if replay:
            run_config = json.loads(config_path.read_text())
            cases = reasoner_evidence_cases(cases, agent_dir, run_config)
        if args.retry_thinking_limit_from:
            cases = thinking_limit_cases(cases, args.retry_thinking_limit_from.resolve())
        if args.compare_only:
            compare(cases, agent_dir, output_dir)
            return 0

        config = (run_config if replay else json.loads(config_path.read_text()))["config"]
        max_tokens = args.max_tokens
        if max_tokens is None and replay:
            max_tokens = config["roles"]["reasoner"]["max_tokens"]
        evaluation.validate_thinking_budget(
            parser, args.thinking_token_budget, args.enable_thinking, 8192 if max_tokens is None else max_tokens,
        )
        # The older A100 launcher used this fallback to avoid FlashInfer sampling JIT.
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        os.environ.setdefault("NCCL_IB_DISABLE", "1")
        os.environ.setdefault("NCCL_NET", "Socket")
        command = [
            "--model-path", str(args.model_path or config["model_path"]),
            "--images-dir", str(args.images_dir or config["images_dir"]),
            "--output-dir", str(output_dir), "--gpu-ids", args.gpu_ids,
            "--concurrency", str(args.concurrency), "--max-num-seqs", str(args.concurrency),
            "--document-scheduling" if args.document_scheduling else "--no-document-scheduling",
            "--shard-strategy", "document", "--document-window", "4", "--document-warmup",
            "--enable-prefix-caching", "--mm-processor-cache-gb", "4",
            "--no-truncate-long-documents" if gold or replay else "--truncate-long-documents",
            "--input-token-limit", "260000",
            "--enable-thinking" if args.enable_thinking else "--no-enable-thinking",
            "--seed", str(config["seed"] if replay else 0), "--timeout", "900", "--limit", str(args.limit),
        ]
        if args.gold_evidence_ocr_crops or replay:
            blocks = agent_dir / "snapshot/inputs/blocks.jsonl" if replay else config["blocks"]
            command += ["--evidence-ocr-crops", "--blocks", str(args.blocks or blocks),
                        "--crop-root", str(args.crop_root or config["crop_root"])]
        if replay:
            command += ["--max-model-len", str(config["max_model_len"]), "--max-pixels", str(config["max_pixels"]),
                        "--extract-max-tokens", str(config["roles"]["extractor"]["max_tokens"])]
        if max_tokens is not None:
            command += ["--max-tokens", str(max_tokens)]
        if args.thinking_token_budget is not None:
            command += ["--thinking-token-budget", str(args.thinking_token_budget)]
        if args.ports is not None:
            command += ["--ports", args.ports]
        command += evaluation.answer_sampling_cli(generation_sampling)
        if args.dry_run:
            with TemporaryDirectory(prefix="longdoc_answerable_") as temp:
                path = Path(temp) / "answerable_samples.json"
                evaluation.save_json(path, cases)
                return run_replicas.main([*command, "--input", str(path), "--dry-run"])

        path = output_dir / "answerable_samples.json"
        if path.exists():
            if json.loads(path.read_text()) != cases:
                raise ValueError(f"Frozen answerable input differs from {path}; use a new --output-dir")
        else:
            evaluation.save_json(path, cases)

        exit_code = run_replicas.main([*command, "--input", str(path)])
        if (output_dir / "merged.json").is_file():
            compare(cases, agent_dir, output_dir)
        return exit_code
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
