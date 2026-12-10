"""Sweep page-only and page/OCR/crop RAG on saved NVIDIA ColEmbed rankings."""

import argparse
import ast
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import Event

import requests
from tqdm import tqdm

from agent.launcher import cleanup_guard, interrupt_handler, stop_groups, wait_ready
from agent.logging import atomic, read, sha

# Reuse the e2e evaluator's request and scoring functions without launching its CLI per K.
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import evaluate_qwen35_mmlongbench as e2e
from evidence_input import EvidenceInput
from run_replicas import native_context, port_available


ROOT = SCRIPT_DIR.parents[1]
OUTPUT = ROOT / "output/mmlongbench"
RANKINGS = ROOT / "output/agent/retrieval_baselines_original_questions_nvidia"
REFERENCES = {"images": OUTPUT / "qwen35_a100_answerable_gold",
              "images_ocr_crops": OUTPUT / "qwen35_gold_ocr_crops"}
MODEL = "qwen35-mmlongbench"
GENERATION_TOKENS = 8192
EXTRACTION_TOKENS = 2048
MAX_PIXELS = 1048576


def prepare(args):
    reference_files = [p / "answerable_samples.json" for p in REFERENCES.values()]
    cases = read(reference_files[0])
    if cases != read(reference_files[1]):
        raise ValueError("The image and image/OCR/crop reference cohorts differ")

    ranking_file = args.rankings_dir / "colembed_rankings.json"
    question_file = args.rankings_dir / "questions.json"
    saved = read(ranking_file)
    rankings, questions = saved["rankings"], read(question_file)["questions"]
    ids = {str(case["benchmark_sample_index"]) for case in cases}
    if (saved.get("backend") != "nvidia" or not saved.get("index_id") or not ids or
            len(ids) != len(cases) or ids != rankings.keys() or ids != questions.keys()):
        raise ValueError("Saved NVIDIA ColEmbed rankings do not match the entire reference cohort")

    images = args.data_dir / "images_1024"
    docs = {doc: e2e.page_paths(images, doc) for doc in {case["doc_id"] for case in cases[:args.limit or None]}}
    plans = {k: [] for k in args.ks}
    for case in cases[:args.limit or None]:
        index = str(case["benchmark_sample_index"])
        reference = questions[index]
        gold = {p - 1 for p in ast.literal_eval(case["evidence_pages"])}
        if (case["answer"] == "Not answerable" or case["doc_id"] != reference["doc_id"] or
                case["question"] != reference["query"] or gold != set(reference["gold_pages"])):
            raise ValueError(f"Ranking and reference question differ at sample {index}")
        pdf = docs[case["doc_id"]]
        ranked = [page for page, _ in rankings[index]["ranking"]]
        if (len(ranked) != len(pdf) or any(type(page) is not int for page in ranked) or
                set(ranked) != set(range(len(pdf)))):
            raise ValueError(f"Ranking does not enumerate the physical pages at sample {index}")
        for k in args.ks:
            pages = sorted(ranked[:k])
            row = {**case, "input_page_indices": pages, "requested_top_k": k, "effective_top_k": len(pages),
                   "retrieved_all_gold": gold <= set(pages)}
            plans[k].append((row, e2e.select_input_pages(pdf, row)))

    largest_sets = {paths for _, paths in plans[max(args.ks)]}
    evidence = EvidenceInput(largest_sets, args.data_dir / "stage2_blocks_cache.jsonl", args.data_dir / "visual_crops")
    max_images = max(len(evidence.image_paths(paths)) for paths in largest_sets)
    max_visual = 0
    for paths in largest_sets:
        visual, pixels = e2e.input_image_info(paths, evidence, MAX_PIXELS)
        if pixels > MAX_PIXELS or visual + GENERATION_TOKENS >= args.max_model_len:
            raise ValueError(f"Selected input exceeds image or context capacity: {paths[0].parent.name}")
        max_visual = max(max_visual, visual)

    prompt = e2e.EXTRACTION_PROMPT_PATH.read_text(encoding="utf-8")
    sources = [*reference_files, ranking_file, question_file, e2e.EXTRACTION_PROMPT_PATH, e2e.SCORER_PATH,
               Path(__file__).resolve(), Path(e2e.__file__), SCRIPT_DIR / "evidence_input.py",
               ROOT / "agent/documents.py", SCRIPT_DIR / "serve_qwen35_mmlongbench.sh"]
    config = {"ks": args.ks, "questions": len(plans[args.ks[0]]), "limit": args.limit,
              "sources": {str(path): sha(path) for path in sources}, "index_id": saved["index_id"],
              "model_path": str(args.model_path), "model_config_sha256": sha(args.model_path / "config.json"),
              "weights": {p.name: [p.stat().st_size, p.stat().st_mtime_ns]
                          for p in sorted(args.model_path.glob("*.safetensors"))},
              "input_order": "select_by_rank_then_sort_by_physical_page", "evidence_content": evidence.metadata,
              "max_model_len": args.max_model_len, "max_pixels": MAX_PIXELS, "thinking": False, "seed": 0,
              "generation_max_tokens": GENERATION_TOKENS, "extraction_max_tokens": EXTRACTION_TOKENS}
    print(f"Questions: {config['questions']}; K: {args.ks}; max images/request: {max_images}; "
          f"max estimated visual tokens: {max_visual}. Output: {args.output_dir}", flush=True)
    return plans, evidence, max_images, prompt, config


def checkpoint(output, arm, case):
    return (output / "samples" / arm / f"sample_{case['benchmark_sample_index']:04d}" /
            f"k{case['effective_top_k']:02d}.json")


def evaluate(path, case, paths, evidence, prompt, url, timeout, stopping):
    if stopping.is_set():
        return
    result = read(path) if path.exists() else {}
    phase = "generation"
    try:
        with requests.Session() as session:
            session.trust_env = False
            if not result.get("response"):
                # The e2e cache is keyed by pages alone, so keep the OCR/crop renderer off that cache.
                question = case["question"]
                messages = (e2e.evidence_generation_messages(question, evidence.content(paths)) if evidence else
                            e2e.generation_messages(paths, question))
                answer, info = e2e.chat(session, url, MODEL, "", messages,
                                        GENERATION_TOKENS, timeout, False, max_pixels=MAX_PIXELS, min_pixels=1024, seed=0)
                result.update(response=answer, generation=info, status="predicted")
                e2e.require_answer_text(answer, info)
                atomic(path, result)
            if stopping.is_set():
                return
            phase = "extraction_scoring"
            messages = e2e.extraction_messages(case["question"], result["response"], prompt)
            text, info = e2e.chat(session, url, MODEL, "", messages, EXTRACTION_TOKENS, timeout, False, seed=0)
            result.update(extracted_res=text, extraction=info)
            e2e.require_answer_text(text, info)
            pred = e2e.parse_prediction(text)
            result.update(pred=pred, score=e2e.official_score(case, pred), status="complete")
            result.pop("error", None)
        result.pop("error_phase", None)
    except (OSError, ValueError, TypeError, KeyError, IndexError, SyntaxError, requests.RequestException) as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}", error_phase=phase, score=0.0)
        result.pop("pred", None)
    atomic(path, result)


def report(output, k, plan, summary):
    count = len(plan)
    row = {"k": k, "questions": count, "retrieved_all_gold": sum(case["retrieved_all_gold"] for case, _ in plan),
           "short_document_questions": sum(case["effective_top_k"] < k for case, _ in plan)}
    for arm in REFERENCES:
        rows = []
        for case, _ in plan:
            path = checkpoint(output, arm, case)
            rows.append({**case, **(read(path) if path.is_file() else {"status": "pending"})})
        destination = output / arm / f"top_{k:02d}" / "merged.json"
        atomic(destination, rows)
        e2e.report(rows, destination)
        stats = read(destination.with_suffix(".summary.json"))
        row[arm] = {"accuracy": stats["accuracy_with_incomplete_as_zero"],
                    "f1": stats["f1_with_incomplete_as_zero"],
                    **{key: stats[key] for key in ("complete", "errors", "pending")}}
    summary.append(row)
    atomic(output / "summary.json", summary)
    lines = ["# ColEmbed RAG", "", "| K | Questions | All gold retrieved | Images ACC | Images F1 | "
             "Images scored/errors/pending | Images + OCR + crops ACC | Images + OCR + crops F1 | "
             "Images + OCR + crops scored/errors/pending |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for item in summary:
        n, hit = item["questions"], item["retrieved_all_gold"]
        fields = [str(item["k"]), str(n), f"{hit}/{n} ({hit/n:.2%})"]
        for arm in REFERENCES:
            stats = item[arm]
            fields += [f"{stats['accuracy']:.2%}", f"{stats['f1']:.2%}",
                       f"{stats['complete']}/{stats['errors']}/{stats['pending']}"]
        lines.append("| " + " | ".join(fields) + " |")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def server_env(args, max_images):
    env = os.environ.copy()
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    env.update(GPU_IDS=str(args.gpu_id), PORT=str(args.port), MODEL_PATH=str(args.model_path),
               TENSOR_PARALLEL_SIZE="1", DTYPE="bfloat16", PYTHON_BIN=sys.executable, CPU_OFFLOAD_GB="0",
               VLLM_GPU_MEMORY_UTILIZATION=str(args.gpu_memory_utilization), VLLM_BATCH_INVARIANT="0",
               MAX_MODEL_LEN=str(args.max_model_len), MAX_NUM_SEQS=str(args.concurrency), MAX_NUM_BATCHED_TOKENS="4096",
               MAX_PAGES=str(max_images), MAX_PIXELS=str(MAX_PIXELS), MIN_PIXELS="1024", PROFILE_IMAGE_EDGE="1024",
               MODEL_SEED="0", MM_PROCESSOR_CACHE_GB="4", ENABLE_PREFIX_CACHING="1", ENFORCE_EAGER="1",
               SERVER_LOGDIR=str(args.output_dir / "server0"), DRY_RUN="0")
    return env


def run(args, plans, evidence, max_images, prompt):
    output = args.output_dir
    groups, seen = {}, set()
    for k, plan in plans.items():
        jobs = groups[k] = []
        for case, paths in plan:
            for arm in REFERENCES:
                path = checkpoint(output, arm, case)
                if path in seen:
                    continue
                seen.add(path)
                if not path.exists() or read(path)["status"] != "complete":
                    jobs.append((path, case, paths, evidence if arm == "images_ocr_crops" else None))

    url = f"http://127.0.0.1:{args.port}/v1"
    stopping = Event()
    server = pool = None
    summary = []
    try:
        with interrupt_handler():
            if any(groups.values()):
                if not port_available(args.port):
                    raise ValueError(f"Port {args.port} is occupied; pass a free --port")
                server_dir = output / "server0"
                server_dir.mkdir(exist_ok=True)
                atomic(server_dir / "deployment.json", {
                    "gpu_id": args.gpu_id, "port": args.port, "concurrency": args.concurrency,
                    "gpu_memory_utilization": args.gpu_memory_utilization, "max_images": max_images,
                })
                with (server_dir / "launcher.log").open("a", encoding="utf-8") as log:
                    server = subprocess.Popen(["bash", str(SCRIPT_DIR / "serve_qwen35_mmlongbench.sh")],
                                              cwd=ROOT, env=server_env(args, max_images),
                                              stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                print(f"Starting GPU {args.gpu_id}, concurrent requests={args.concurrency}, "
                      f"vLLM memory fraction={args.gpu_memory_utilization}. Log: {server_dir / 'launcher.log'}", flush=True)
                wait_ready([server], [args.port], {"roles": {"locator": {"model": MODEL}}}, args.ready_timeout)
                pool = ThreadPoolExecutor(max_workers=args.concurrency)

            with tqdm(total=sum(map(len, groups.values())), desc="RAG", unit="answer") as bar:
                for k, jobs in groups.items():
                    bar.set_postfix_str(f"K={k}")
                    if jobs:
                        pending = {pool.submit(evaluate, *job, prompt, url, args.timeout, stopping) for job in jobs}
                        while pending:
                            if server.poll() is not None:
                                raise RuntimeError(f"vLLM exited; inspect {output / 'server0/server.log'}")
                            done, pending = wait(pending, timeout=2, return_when=FIRST_COMPLETED)
                            for task in done:
                                task.result()
                            bar.update(len(done))
                    report(output, k, plans[k], summary)
    except KeyboardInterrupt:
        print("Interrupted. Repeat the same command to resume from saved answers.", flush=True)
        return 130
    finally:
        with cleanup_guard():
            stopping.set()
            if server is not None:
                stop_groups([server], signal.SIGTERM, 15)
            if pool is not None:
                pool.shutdown(cancel_futures=True)
    print(f"RAG summary: {output / 'summary.md'}", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--port", type=int, default=8056)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.50)
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent / "data/mmlongbench")
    parser.add_argument("--model-path", type=Path, default=ROOT.parent.parent / "models/Qwen3.5-9B")
    parser.add_argument("--rankings-dir", type=Path, default=RANKINGS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--ks", nargs="+", type=int, default=list(range(1, 16)))
    parser.add_argument("--limit", type=int, default=0, help="First N questions for a smoke run; 0 uses the whole cohort")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--ready-timeout", type=float, default=1200)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if (args.gpu_id < 0 or args.limit < 0 or not 1 <= args.port <= 65535 or args.concurrency < 1 or
            not 0 < args.gpu_memory_utilization < 1 or min(args.timeout, args.ready_timeout) <= 0 or
            min(args.ks) < 1 or max(args.ks) > 15 or len(args.ks) != len(set(args.ks))):
        parser.error("Check GPU, port, concurrency, memory fraction, timeout, limit, and distinct K values in 1..15")
    args.ks.sort()
    args.data_dir, args.model_path, args.rankings_dir = (p.resolve() for p in
                                                       (args.data_dir, args.model_path, args.rankings_dir))
    name = f"qwen35_a100_colembed_rag_c{args.concurrency}" + (f"_smoke_n{args.limit}" if args.limit else "")
    args.output_dir = (args.output_dir or OUTPUT / name).resolve()
    if any(args.output_dir.is_relative_to(path) for path in [args.rankings_dir, *REFERENCES.values()]):
        parser.error("Choose an output directory outside the reference experiments")
    try:
        if not GENERATION_TOKENS < args.max_model_len <= native_context(args.model_path):
            raise ValueError("max-model-len must fit the native context and exceed the generation budget")
        plans, evidence, max_images, prompt, config = prepare(args)
        if args.dry_run:
            unique = {checkpoint(args.output_dir, arm, case) for group in plans.values()
                      for case, _ in group for arm in REFERENCES}
            print(f"Dry run: {len(unique)} distinct answers; GPU {args.gpu_id}, concurrent requests={args.concurrency}, "
                  f"memory fraction={args.gpu_memory_utilization}, max context={args.max_model_len}.", flush=True)
            return 0
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / ".run.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("Another evaluator owns this output directory") from exc
            saved = args.output_dir / "run_config.json"
            if saved.exists():
                if read(saved) != config:
                    raise ValueError("Evaluation config differs from the saved run; use a different --output-dir")
            else:
                atomic(saved, config)
            return run(args, plans, evidence, max_images, prompt)
    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
