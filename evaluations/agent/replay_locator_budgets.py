"""Replay the 48 terminal Locator failures with budgets 2048 and 4096 on one shared GPU."""

import argparse
from collections import Counter
import copy
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
from tempfile import TemporaryDirectory

from agent.cli import parser as agent_parser
from agent.config import validate
from agent.documents import select_cases
from agent.launcher import cleanup_guard, interrupt_handler, launch, port_available, server_command, stop_groups, wait_ready
from agent.logging import atomic, read
from agent.retrieval import check_service, load_index


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "output/agent/a100_2gpu_tp1_colembed_nvidia_initial_search10_reasoner_v2_raw_answerable_c32_mm3"
OUTPUT = ROOT / "output/agent/a100_1gpu_tp1_initial_search10_locator_failure48_budgets_c32"
BUDGETS = (2048, 4096)
TARGETS = {"output_truncated": 31, "timeout": 17}


def terminal_role(root, row):
    trace = (root / "samples" / f"sample_{row['_sample_index']:04d}" / Path(row["agent_trace"]).name)
    role = None
    with trace.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] == "llm_request" and event["role"] in {"locator", "reasoner"}:
                role = event["role"]
    return role


def select_failures(source):
    run = read(source / "run_config.json")
    config = run["config"]
    if (run["schema"] != 3 or not all(config.get(key) for key in ("initial_search", "reasoner_v2", "answerable_only"))
            or config.get("locator_thinking_token_budget") is not None or not config.get("colembed")):
        raise ValueError("Expected the original-query first-search Agent v2 run without a Locator budget")
    rows = read(source / "merged.json")
    cohort = {}
    for row in rows:
        reason = row.get("stop_reason")
        if reason not in TARGETS or terminal_role(source, row) != "locator":
            continue
        index = row["_sample_index"]
        if index in cohort or row.get("input_fingerprint") != run["fingerprint"]:
            raise ValueError(f"Invalid source record for sample {index}")
        cohort[index] = reason
    if Counter(cohort.values()) != TARGETS:
        raise ValueError(f"Expected {TARGETS}, found {dict(Counter(cohort.values()))}")
    indices = ",".join(map(str, sorted(cohort)))
    active = select_cases(config["samples"], indices, answerable_only=True)
    frozen = {case["_sample_index"]: case for case in read(source / "snapshot/inputs/cases.json")}
    if len(active) != len(cohort) or any(case != frozen.get(case["_sample_index"]) for case in active):
        raise ValueError("The current dataset differs from the frozen source questions")
    return run, cohort, indices


def evaluation_args(options, budget, indices):
    folder = options.output_dir / f"budget{budget}"
    return agent_parser().parse_args(["eval", "--no-serve", "--gpu-ids", str(options.gpu_id),
                                      "--ports", str(options.port), "--concurrency", str(options.concurrency),
                                      "--shard-strategy", "document", "--document-window", "4", "--asset-mode", "reference",
                                      "--indices", indices, "--output-dir", str(folder)])


def stats(root, indices):
    path = root / "merged.json"
    if not path.is_file():
        return None
    rows = {row["_sample_index"]: row for row in read(path)}
    if not set(indices) <= rows.keys():
        raise ValueError(f"Missing replay rows in {path}")
    selected = [rows[i] for i in indices]
    locator_ends = Counter(row["stop_reason"] for row in selected
                           if row.get("stop_reason") in TARGETS and terminal_role(root, row) == "locator")
    return {
        "Locator truncations": locator_ends["output_truncated"],
        "Locator timeouts": locator_ends["timeout"],
        "Round limit reached": sum(row.get("stop_reason") == "max_rounds" for row in selected),
        "Reached Reasoner": sum(row.get("agent_cost", {}).get("by_role", {}).get("reasoner", {}).get("requests", 0) > 0
                                for row in selected),
        "Scored": sum(row.get("scoring_status") == "scored" for row in selected),
        "Official full score": sum(row["score"] == 1 for row in selected),
        "Pending": sum(row.get("scoring_status") not in {"scored", "not_answered", "error"} for row in selected),
        "Official ACC": f"{sum(row['score'] for row in selected) / len(selected):.2%}",
    }


def write_comparison(output, source, cohort):
    groups = [("All terminal Locator failures", list(cohort))]
    groups.extend((f"Original {reason} questions", [i for i, stop in cohort.items() if stop == reason]) for reason in TARGETS)
    lines = ["# Locator thinking budget replay", "",
             "The same questions are used in each column. Failed and pending questions count as zero.", ""]
    for title, indices in groups:
        columns = [stats(root, indices) for root in (source, *(output / f"budget{n}" for n in BUDGETS))]
        lines.extend([f"## {title} ({len(indices)})", "",
                      "| Metric | Original | Budget 2048 | Budget 4096 |", "|---|---:|---:|---:|"])
        for metric in columns[0]:
            values = [str(column[metric]) if column is not None else "—" for column in columns]
            lines.append("| " + " | ".join([metric, *values]) + " |")
        lines.append("")
    (output / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def run_replay(options, config, indices, cohort, command):
    output = options.output_dir
    check_service(config["colembed"])
    if not port_available(options.port):
        raise ValueError(f"Agent port {options.port} is in use; choose a free --port")
    log_dir = output / "server0"
    log_dir.mkdir(exist_ok=True)
    servers = []
    with TemporaryDirectory(prefix="longdoc_locator_budget_") as cache:
        env = os.environ.copy()
        for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "NPROC_PER_NODE"):
            env.pop(name, None)
        env.update(CUDA_VISIBLE_DEVICES=str(options.gpu_id), CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONUNBUFFERED="1",
                   VLLM_USE_V2_MODEL_RUNNER="0", TRITON_CACHE_DIR=f"{cache}/triton",
                   TORCHINDUCTOR_CACHE_DIR=f"{cache}/torchinductor", VLLM_CACHE_ROOT=f"{cache}/vllm")
        env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        env.setdefault("NCCL_IB_DISABLE", "1")
        env.setdefault("NCCL_NET", "Socket")
        env.setdefault("OMP_NUM_THREADS", "4")
        env["LIBRARY_PATH"] = "/usr/lib/x86_64-linux-gnu:" + env.get("LIBRARY_PATH", "")
        try:
            with interrupt_handler():
                with (log_dir / "server.log").open("a", encoding="utf-8") as handle:
                    server = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                              start_new_session=True)
                    servers.append(server)
                atomic(log_dir / "launch.json", {"gpu": options.gpu_id, "port": options.port,
                                                  "pid": server.pid, "command": command, "model_runner": "V1"})
                print(f"Starting GPU {options.gpu_id}; vLLM log {log_dir / 'server.log'}", flush=True)
                wait_ready(servers, [options.port], config, options.ready_timeout)
                for budget in BUDGETS:
                    if server.poll() is not None:
                        raise RuntimeError(f"vLLM exited; inspect {log_dir / 'server.log'}")
                    print(f"Running Locator budget {budget} on {len(cohort)} questions", flush=True)
                    arm_config = validate({**config, "locator_thinking_token_budget": budget})
                    status = launch(evaluation_args(options, budget, indices), arm_config)
                    write_comparison(output, options.source_dir, cohort)
                    if status:
                        return status
        except KeyboardInterrupt:
            return 130
        finally:
            with cleanup_guard():
                stop_groups(servers, signal.SIGTERM, 15)
    print(f"Comparison saved to {output / 'comparison.md'}", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--colembed-url", default="http://127.0.0.1:18092")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--port", type=int, default=18071)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.50)
    parser.add_argument("--ready-timeout", type=float, default=1200)
    parser.add_argument("--dry-run", action="store_true", help="Validate the cohort and print the plan without starting services")
    args = parser.parse_args(argv)
    if (args.gpu_id < 0 or not 1 <= args.port <= 65535 or args.concurrency < 1 or args.ready_timeout <= 0 or
            not 0 < args.gpu_memory_utilization < 1 or not args.colembed_url.startswith(("http://", "https://"))):
        parser.error("Check GPU ID, port, concurrency, memory fraction, readiness timeout and ColEmbed URL")
    args.source_dir, args.output_dir = args.source_dir.resolve(), args.output_dir.resolve()
    if args.output_dir.is_relative_to(args.source_dir) or args.source_dir.is_relative_to(args.output_dir):
        parser.error("Use a separate output directory outside the original run")

    try:
        run, cohort, indices = select_failures(args.source_dir)
        config = copy.deepcopy(run["config"])
        config["colembed"]["url"] = args.colembed_url.rstrip("/")
        index = load_index(config["colembed"]["index_dir"], backend="transformers")
        if index["index_id"] != config["colembed"]["index_id"]:
            raise ValueError("The local ColEmbed index differs from the source experiment")
        config["server"]["gpu_memory_utilization"] = args.gpu_memory_utilization
        config = validate(config)
        command = server_command(config, args.port, args.concurrency)
        plan = {"source": str(args.source_dir), "source_fingerprint": run["fingerprint"],
                "original_stop_reasons": {str(i): reason for i, reason in cohort.items()},
                "gpu": args.gpu_id, "port": args.port, "concurrency": args.concurrency,
                "gpu_memory_utilization": args.gpu_memory_utilization, "colembed": config["colembed"], "budgets": list(BUDGETS)}
        print(f"Selected 48 questions: {TARGETS}; budgets {BUDGETS}. Output: {args.output_dir}", flush=True)
        if args.dry_run:
            print(f"CUDA_VISIBLE_DEVICES={args.gpu_id} VLLM_USE_V2_MODEL_RUNNER=0 {shlex.join(command)}")
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / ".replay.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("A replay already owns this output directory") from exc
            path = args.output_dir / "cohort.json"
            if path.exists() and read(path) != plan:
                raise ValueError("Replay plan differs from the saved run; use a separate --output-dir")
            atomic(path, plan)
            return run_replay(args, config, indices, cohort, command)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
