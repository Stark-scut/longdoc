"""Rank each question's document with its original question and report evidence coverage."""

import argparse
import ast
from collections import defaultdict
import fcntl
import json
from pathlib import Path

from tqdm import tqdm

from agent.client import Failure
from agent.documents import Documents, doc_key
from agent.logging import atomic, read, sha
from agent.retrieval import check_service, load_index, rank_pages, verify_index_images
from .colembed_reference import NVIDIA_INDEX, NvidiaColEmbed, load_reference_index
from .serve_colembed import DEFAULT_INDEX


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "output/agent/a100_4gpu_tp1_status_c4_mm3"
DEFAULT_OUTPUT = ROOT / "output/agent/retrieval_baselines_original_questions"
NVIDIA_OUTPUT = DEFAULT_OUTPUT.with_name(DEFAULT_OUTPUT.name + "_nvidia")
METHODS = ("bm25", "colembed")


def load_inputs(source, limit):
    run = read(source / "run_config.json")
    frozen = source / "snapshot/inputs"
    cohort_files = ("cases.json", "assets.json", "blocks.jsonl", "captions.jsonl")
    for name in cohort_files:
        if sha(frozen / name) != run["snapshot_files"]["inputs/" + name]:
            raise ValueError(f"Frozen benchmark file differs from the source run: {frozen / name}")
    inventory = read(frozen / "assets.json")
    physical = {doc: {item["page"] for item in assets if item["kind"] == "page"}
                for doc, assets in inventory.items()}
    cases = {}
    excluded = {"empty": [], "out_of_bounds": []}
    for row in read(frozen / "cases.json"):
        if row["answer"] == "Not answerable":
            continue
        index = row["_sample_index"]
        labels = row["evidence_pages"]
        gold = {p - 1 for p in (ast.literal_eval(labels) if isinstance(labels, str) else labels)}
        doc = doc_key(row["doc_id"])
        if not gold or not gold <= physical[doc]:
            excluded["out_of_bounds" if gold else "empty"].append(index)
            continue
        key = str(index)
        if key in cases:
            raise ValueError(f"Duplicate benchmark question ID {index}")
        cases[key] = {"doc_id": row["doc_id"], "query": row["question"], "gold_pages": sorted(gold)}
    if limit:
        cases = dict(list(cases.items())[:limit])
    if not cases:
        raise ValueError("No answerable questions have valid annotated pages")
    docs = {doc_key(case["doc_id"]) for case in cases.values()}
    config = dict(run["config"], blocks=str(frozen / "blocks.jsonl"), captions=str(frozen / "captions.jsonl"))
    return run["fingerprint"], cases, excluded, config, {doc: inventory[doc] for doc in docs}


def run_ranker(method, path, checkpoint, cases, config, inventory, index_dir, url,
               *, reference_index=None, query_batch_size=8):
    rankings = checkpoint["rankings"]
    pending = cases.keys() - rankings.keys()
    if not pending:
        return
    # Keep consecutive questions from the same PDF together for both index caches.
    grouped = defaultdict(list)
    for index, case in cases.items():
        if index in pending:
            grouped[case["doc_id"]].append(index)
    physical = {doc: {asset["page"] for asset in assets if asset["kind"] == "page"}
                for doc, assets in inventory.items()}
    if method == "bm25":
        documents = Documents(config, grouped, max_cached=1)
    elif reference_index is not None:
        reference = NvidiaColEmbed(index_dir, reference_index)
    else:
        retrieval = {"url": url.rstrip("/"), "index_dir": str(index_dir), "index_id": checkpoint["index_id"]}
        verify_index_images(retrieval, inventory)
        check_service(retrieval)

    try:
        with tqdm(total=len(cases), initial=len(rankings), desc=method, unit="question") as progress:
            for doc_id, indices in grouped.items():
                pages = physical[doc_key(doc_id)]
                if method == "bm25":
                    document = documents[doc_id]
                    if document.pages.keys() != pages:
                        raise ValueError(f"BM25 page inventory differs from the source run: {doc_id}")
                elif reference_index is not None:
                    queries = [cases[index]["query"] for index in indices]
                    doc_rankings = iter(reference.rank(doc_id, queries, query_batch_size))
                for index in indices:
                    case = cases[index]
                    try:
                        if method == "bm25":
                            hits = document.search(case["query"], len(pages))
                            ranking = [(hit["page"], hit["score"]) for hit in hits]
                        elif reference_index is not None:
                            ranking = next(doc_rankings)
                        else:
                            ranking = rank_pages(retrieval, doc_id, case["query"], len(pages), pages)
                    except Failure as exc:
                        raise ValueError(f"{method}: benchmark sample {index} ({doc_id}): {exc}") from exc
                    positions = {page: rank for rank, (page, _) in enumerate(ranking, 1)}
                    rankings[index] = {"ranking": ranking,
                                       "worst_gold_rank": max(positions[p] for p in case["gold_pages"])}
                    progress.update()
                    if len(rankings) % 25 == 0:
                        atomic(path, checkpoint)
    finally:
        atomic(path, checkpoint)


def summarize(cases, rankings, ks):
    groups = {
        "all": list(cases),
        "single_page": [index for index, case in cases.items() if len(case["gold_pages"]) == 1],
        "multi_page": [index for index, case in cases.items() if len(case["gold_pages"]) > 1],
    }
    result = {}
    for group, indices in groups.items():
        size = len(indices)
        rows = []
        for k in ks:
            hits = {method: {index for index in indices if by_index[index]["worst_gold_rank"] <= k}
                    for method, by_index in rankings.items()}
            counts = {"upper_bound": sum(len(cases[index]["gold_pages"]) <= k for index in indices)}
            counts.update({method: len(found) for method, found in hits.items()})
            if all(method in hits for method in METHODS):
                bm25, colembed = (hits[method] for method in METHODS)
                counts.update(bm25_only=len(bm25 - colembed), colembed_only=len(colembed - bm25),
                              either=len(bm25 | colembed))
            rows.append({"k": k, "questions": size, "counts": counts,
                         "rates": {name: count / size if size else None for name, count in counts.items()}})
        result[group] = rows
    return result


def markdown(summary):
    lines = ["| Group | K | Questions | Upper bound | BM25 | ColEmbed | BM25 only | ColEmbed only | Either |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    columns = ("upper_bound", "bm25", "colembed", "bm25_only", "colembed_only", "either")
    for group, rows in summary.items():
        for row in rows:
            values = [f"{row['counts'][key]} ({row['rates'][key]:.2%})" if row["rates"].get(key) is not None
                      else "—" for key in columns]
            lines.append("| " + " | ".join([group, str(row["k"]), str(row["questions"]), *values]) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-dir", type=Path, default=DEFAULT_SOURCE, help="Source of frozen benchmark inputs")
    parser.add_argument("--output-dir", type=Path, help="Defaults to a separate directory for each backend")
    parser.add_argument("--retriever", choices=("both", *METHODS), default="both")
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 10, 20, 30])
    parser.add_argument("--limit", type=int, default=0, help="Use a separate output directory for a smoke run")
    parser.add_argument("--colembed-backend", choices=("vllm", "nvidia"), default="vllm",
                        help="Use the existing vLLM service or NVIDIA Transformers reference methods on CUDA")
    parser.add_argument("--colembed-index-dir", type=Path, help="Defaults to the selected backend's existing index")
    parser.add_argument("--colembed-url", default="http://127.0.0.1:8091")
    parser.add_argument("--query-batch-size", type=int, default=8, help="Queries per NVIDIA encoding batch")
    args = parser.parse_args(argv)
    if min(args.ks) < 1 or args.limit < 0:
        parser.error("K must be positive and limit must be nonnegative")
    if args.query_batch_size < 1:
        parser.error("Query batch size must be positive")
    nvidia = args.colembed_backend == "nvidia"
    index_dir = (args.colembed_index_dir or (NVIDIA_INDEX if nvidia else DEFAULT_INDEX)).resolve()
    source = args.agent_dir.resolve()
    output = (args.output_dir or (NVIDIA_OUTPUT if nvidia else DEFAULT_OUTPUT)).resolve()
    if output == source or source in output.parents:
        parser.error("Use an output directory outside the source Agent run")
    try:
        run_id, cases, excluded, config, inventory = load_inputs(source, args.limit)
        methods = METHODS if args.retriever == "both" else (args.retriever,)
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            cohort_path = output / "questions.json"
            cohort = {"source_fingerprint": run_id, "excluded_sample_indices": excluded, "questions": cases}
            if cohort_path.exists() and read(cohort_path) != cohort:
                raise ValueError("Frozen cohort differs from this output directory. Use a new --output-dir.")
            if not cohort_path.exists():
                atomic(cohort_path, cohort)

            complete = {}
            for method in METHODS:
                path = output / f"{method}_rankings.json"
                saved = read(path) if path.exists() else {"rankings": {}}
                if method in methods:
                    reference_index = None
                    if method == "colembed":
                        if nvidia:
                            reference_index = load_reference_index(index_dir, inventory)
                            saved["backend"] = "nvidia"
                        index_id = (reference_index if nvidia else load_index(index_dir))["index_id"]
                        if saved.get("index_id", index_id) != index_id:
                            raise ValueError("ColEmbed index changed. Use a new --output-dir.")
                        saved["index_id"] = index_id
                    run_ranker(method, path, saved, cases, config, inventory, index_dir, args.colembed_url,
                               reference_index=reference_index, query_batch_size=args.query_batch_size)
                if saved["rankings"].keys() == cases.keys():
                    complete[method] = saved["rankings"]
                if complete:
                    metrics = summarize(cases, complete, sorted(set(args.ks)))
                    atomic(output / "summary.json", metrics)
                    (output / "summary.md").write_text(markdown(metrics), encoding="utf-8")
            print(markdown(metrics), end="")
            print(f"Results: {output}")
        return 0
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
