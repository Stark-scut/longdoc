"""CPU prepare/check, explicit GPU start, and file-only status."""

import argparse
import contextlib
import json
import os
import socket
import subprocess
import sys
import time
import traceback
from importlib.metadata import version
from pathlib import Path

from ..structure.measure import MODEL, REPO, file_sha
from .bench import LEVELS, benchmark
from .inputs import N, image_prompt, prepare, request
from .servers import LIMIT, SEQUENCE_LIMITS, command, preflight, replicas

ROOT = REPO / "output/mmprolong_grpo/throughput_image_v1"
MODULE = "training.mmprolong_grpo.throughput"


def check_inputs(folder):
    path = folder / "workloads.json"
    work = json.loads(path.read_text())
    if (
        work["system_prompt"] != image_prompt()
        or work["n"] != N
        or work["pilot_sha"] != file_sha(folder / "pilot1000.jsonl")
        or work["template_sha"] != file_sha(MODEL / "chat_template.jinja")
        or work["tokenizer_sha"] != file_sha(MODEL / "tokenizer.json")
    ):
        raise ValueError("input or model files changed")
    shards = work["shards"]
    if len(shards) != 2 or any(
        len(s["bench"]) != work["per_gpu"] or len(s["warmup"]) != 2 for s in shards
    ):
        raise ValueError("incomplete workload")
    rows = [r for shard in shards for r in shard["bench"] + shard["warmup"]]
    with (folder / "pilot1000.jsonl").open() as f:
        pilot = [json.loads(line) for line in f]
    if len(pilot) != 1000:
        raise ValueError("pilot size")
    for name in ("group_id", "document_id", "qid", "seed"):
        if len({r[name] for r in rows + pilot}) != len(rows) + len(pilot):
            raise ValueError("overlap in " + name)
    for r in rows:
        body = request(r, "cpu_check")
        if (
            body["n"] != 8
            or body["seed"] % N
            or body["max_tokens"] + r["prompt_tokens"] > 8192
            or len(body["messages"][1]["content"]) != 2 * len(r["pages"]) + 1
        ):
            raise ValueError("invalid request")
    return work


def _run(folder, work, gpus, ports, inputs, limit, levels):
    alias = "mmprolong-" + folder.name
    try:
        print(
            "Runner PID",
            os.getpid(),
            "host",
            socket.gethostname(),
            "output",
            folder,
            flush=True,
        )
        config = {
            "gpus": gpus,
            "ports": ports,
            "levels": levels,
            "max_num_seqs": limit,
            "inflight_per_gpu": [x // N for x in levels],
            "n": N,
            "model": str(MODEL),
            "alias": alias,
            "vllm": version("vllm"),
            "workloads_sha": file_sha(inputs / "workloads.json"),
            "code": {p.name: file_sha(p) for p in Path(__file__).parent.glob("*.py")},
        }
        (folder / "run.json").write_text(json.dumps(config, indent=2) + "\n")
        with replicas(
            folder,
            gpus,
            ports,
            alias,
            limit=limit,
            lock_dir=ROOT if ROOT.is_dir() else None,
        ) as procs:
            benchmark(
                folder, work, gpus, ports, alias, procs, limit=limit, levels=levels
            )
        (folder / "DONE").write_text("OK\n")
        print("Complete", folder / "summary.md", flush=True)
    except BaseException:
        (folder / "FAILED").write_text(traceback.format_exc())
        raise


def _watch(root):
    if not (root / "latest.txt").exists():
        print("No run yet", root)
        return
    folder = root / (root / "latest.txt").read_text().strip()
    for name in ("FAILED", "summary.md", "runner.log", "progress.json"):
        path = folder / name
        if path.is_file():
            print(folder, name)
            print(path.read_text()[-4000:])
            return
    print(folder, "starting")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["prepare", "check", "start", "run", "status"])
    cli.add_argument(
        "--gpus", default="6,7", help="One or two explicitly selected A6000 indices"
    )
    cli.add_argument("--port-base", type=int, default=25166)
    cli.add_argument("--max-num-seqs", type=int, choices=SEQUENCE_LIMITS, default=LIMIT)
    cli.add_argument(
        "--inflight-per-gpu",
        default=",".join(str(x // N) for x in LEVELS),
        help="Comma-separated question windows per GPU, e.g. 16,24,32",
    )
    cli.add_argument(
        "--per-gpu", type=int, default=48, help="Distinct questions per GPU for prepare"
    )
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--worker", help=argparse.SUPPRESS)
    args = cli.parse_args()
    root = args.root.resolve()
    inputs = root / "inputs"
    if args.action == "status":
        return _watch(root)
    try:
        windows = list(map(int, args.inflight_per_gpu.split(",")))
    except ValueError:
        cli.error("expected question counts like 16,24,32")
    if len(set(windows)) != len(windows) or not 1 <= min(windows) <= max(windows) <= 96:
        cli.error("expected distinct counts from 1 to 96")
    levels = tuple(n * N for n in windows)
    limit = args.max_num_seqs
    if args.action == "prepare":
        if args.per_gpu < max(windows):
            cli.error("prepare at least as many questions as the largest window")
        inputs.mkdir(exist_ok=False, parents=True)
        prepare(inputs, per_gpu=args.per_gpu)
    work = check_inputs(inputs)
    if work["per_gpu"] < max(windows):
        cli.error("largest question window exceeds the number of questions per GPU")
    if args.action in {"prepare", "check"}:
        print(
            json.dumps(
                {
                    "pilot": work["pilot"],
                    "benchmark_per_gpu": work["bench"],
                    "inputs": str(inputs),
                    "workloads_sha": file_sha(inputs / "workloads.json"),
                    "inflight_per_gpu": windows,
                    "server_max_num_seqs": limit,
                    "example_server_command": command(
                        "dry-check", args.port_base, limit=limit
                    ),
                },
                indent=2,
            )
        )
        return
    try:
        gpus = [int(x) for x in args.gpus.split(",")]
    except ValueError:
        cli.error("expected indices like 6,7")
    if len(gpus) not in (1, 2) or min(gpus) < 0 or len(set(gpus)) != len(gpus):
        cli.error("use one or two distinct nonnegative GPU indices")
    ports = list(range(args.port_base, args.port_base + len(gpus)))
    if min(ports) < 1024 or max(ports) > 65535:
        cli.error("invalid port range")
    if args.worker:
        if (
            args.action != "run"
            or not args.worker.startswith("run_")
            or Path(args.worker).name != args.worker
        ):
            cli.error("invalid worker directory")
        folder = root / args.worker
        with (folder / "worker.pid").open("x") as log:
            print(os.getpid(), file=log)
        return _run(folder, work, gpus, ports, inputs, limit, levels)
    preflight(gpus, ports)
    folder = root / (time.strftime("run_%Y%m%d_%H%M%S_") + str(os.getpid()))
    folder.mkdir(exist_ok=False)
    latest = root / f".latest-{os.getpid()}"
    latest.write_text(folder.name + "\n")
    latest.replace(root / "latest.txt")
    log_path = folder / "runner.log"
    if args.action == "run":
        with (
            log_path.open("x") as log,
            contextlib.redirect_stdout(log),
            contextlib.redirect_stderr(log),
        ):
            _run(folder, work, gpus, ports, inputs, limit, levels)
        print((folder / "summary.md").read_text())
        return
    with log_path.open("x") as log:
        child = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-u",
                "-m",
                MODULE,
                "run",
                "--gpus",
                args.gpus,
                "--port-base",
                str(args.port_base),
                "--max-num-seqs",
                str(limit),
                "--inflight-per-gpu",
                args.inflight_per_gpu,
                "--root",
                str(root),
                "--worker",
                folder.name,
            ],
            cwd=REPO,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(f"PID {child.pid} on {socket.gethostname()} GPUs {gpus} ports {ports}")
    print(f"tail -F {log_path}")
    print(f"Report {folder / 'summary.md'}")


if __name__ == "__main__":
    main()
