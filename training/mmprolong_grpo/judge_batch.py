"""Judge the two MMProLong pilots or the remaining image batch on two local GPUs."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from . import batch_inputs, remaining_inputs, rollout
from .judge_dispatch import run_replicas, uncached
from .judge_report import write_report
from .judge_workload import inventory, load_rows
from .pilot_store import digest, save
from .progress import _active
from .reward_v3.judge import Judge
from .reward_v3.scoring import reward_sha
from .structure.measure import REPO, file_sha
from .throughput import servers
from .throughput.inputs import N

ROOT = REPO / "output/mmprolong_grpo/judge5000_image_v1"
REMAINING = REPO / "output/mmprolong_grpo/judge28269_image_v1"
MODULE = "training.mmprolong_grpo.judge_batch"
ALIAS = "mmprolong-judge-qwen35-9b-v3"


def _sources(root):
    if root == REMAINING:
        return (remaining_inputs.ROOT,)
    return (rollout.ROOT, batch_inputs.ROOT)


def _config(root):
    # Model files and the selected exports have been checked by load_rows.
    original = json.loads((_sources(root)[0] / "manifest.json").read_text())
    version = digest(
        {
            k: original[k]
            for k in (
                "model",
                "model_files",
                "weights",
                "vllm",
                "dtype",
                "template_sha",
                "tokenizer_sha",
            )
        }
    )
    return {
        "model": ALIAS,
        "version": "qwen35-9b-" + version,
        "max_context": servers.MODEL_LEN,
        "cache": root / "cache",
    }


def _prepare(root):
    count = remaining_inputs.COUNT if root == REMAINING else 5000
    print(
        f"Checking {count:,} questions and {count * N:,} original answers on CPU...",
        flush=True,
    )
    rows = load_rows(remaining=root == REMAINING)
    config = _config(root)
    offline = Judge(**config)
    tasks = inventory(rows, offline)
    pairs = sum(t[1] is not None for t in tasks.values())
    identity = {
        "rollouts": [file_sha(r / "rollouts.jsonl") for r in _sources(root)],
        "model": config["model"],
        "version": config["version"],
        "max_context": config["max_context"],
        "judge_fingerprint": offline.fingerprint,
        "reward_sha": reward_sha(offline),
        "task_keys_sha": digest(sorted(tasks)),
        "tasks": len(tasks),
        "pairs": pairs,
        "binary": len(tasks) - pairs,
    }
    frozen = root / "manifest.json"
    if frozen.is_file() and json.loads(frozen.read_text()) != identity:
        raise ValueError(
            "Frozen inputs or Judge version changed. Refusing to mix results."
        )
    todo = uncached(tasks, offline)
    print(
        f"{len(tasks)} unique verdicts ({len(tasks) - pairs} binary, {pairs} pair sets), "
        f"{len(tasks) - len(todo)} cached, {len(todo)} pending.",
        flush=True,
    )
    return rows, config, tasks, todo, identity


def _run(root, folder, gpus, ports, limit):
    rows, config, tasks, todo, identity = _prepare(root)
    if not (root / "manifest.json").exists():
        save(root / "manifest.json", identity)
    save(
        folder / "run.json",
        {
            "pid": os.getpid(),
            "gpus": gpus,
            "ports": ports,
            "concurrency_per_gpu": limit,
            "pending": len(todo),
            **identity,
        },
    )
    counts = {}
    if todo:
        print(
            f"Starting local text Judge on GPUs {gpus}, ports {ports}, {limit} requests/GPU.",
            flush=True,
        )
        counts = run_replicas(folder, config, tasks, todo, gpus, ports, limit)
    print(
        "Replaying validated cached verdicts on CPU for both scoring modes...",
        flush=True,
    )
    offline = Judge(**config)
    if uncached(tasks, offline):
        raise RuntimeError("Incomplete Judge cache. Run start to resume.")
    report = folder / "report"
    report.mkdir()
    result = write_report(rows, offline, report)
    count = remaining_inputs.COUNT if root == REMAINING else 5000
    for mode in ("strict", "content"):
        r = result[mode]
        if (
            r["groups"] != count
            or r["draws"] != count * N
            or r["pending"]
            or r["missing"]
        ):
            raise RuntimeError(f"Incomplete {mode} scores. Inspect {report}")
        print(
            f"{mode} | content differences {r['kept']}/{count} | nonconstant reward {r['reward_diff']}/{count} | all correct {r['all8']}",
            flush=True,
        )
    marker = {
        "folder": folder.name,
        "by_gpu": counts,
        "tasks": len(tasks),
        "kept": {m: result[m]["kept"] for m in ("strict", "content")},
        "files": {p.name: file_sha(p) for p in report.iterdir() if p.is_file()},
    }
    save(root / "DONE", marker)
    print("DONE", report / "summary.md", flush=True)


def _show_done(root):
    marker = json.loads((root / "DONE").read_text())
    report = root / marker["folder"] / "report"
    for name, sha in marker["files"].items():
        if file_sha(report / name) != sha:
            raise ValueError(f"Changed report file: {name}")
    print(f"DONE | {marker['tasks']} unique requests | retained {marker['kept']}")
    print(report / "summary.md")


def _watch(root, follow):
    if (root / "DONE").exists():
        return _show_done(root)
    if not (root / "latest.json").exists():
        print("No batch yet", root)
        return
    info = json.loads((root / "latest.json").read_text())
    folder = root / info["folder"]
    log = folder / "runner.log"
    try:
        with log.open() as stream:
            while True:
                active = _active(root)
                output = stream.read()
                if output:
                    print(output if follow else output[-1200:], end="", flush=True)
                if (root / "DONE").exists():
                    return _show_done(root)
                if (folder / "FAILED").exists() or not active:
                    raise SystemExit(
                        f"Judge stopped. See {log}. Re-run start to resume."
                    )
                if not follow:
                    print(f"Active PID {info['pid']} | {log}")
                    return
                time.sleep(2)
    except KeyboardInterrupt:
        print("\nViewer closed. Background task unchanged.")


def _start(root, gpus, ports, limit):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Judge batch already running.")
            return
        if (root / "DONE").exists():
            return _show_done(root)
        if not (root / "cache").exists():
            servers.preflight(gpus, ports)
        folder = root / (time.strftime("run_%Y%m%d_%H%M%S_") + str(os.getpid()))
        folder.mkdir()
        cmd = [
            sys.executable,
            "-B",
            "-u",
            "-m",
            MODULE,
            "start",
            "--batch",
            "remaining" if root == REMAINING else "5000",
            "--gpus",
            ",".join(map(str, gpus)),
            "--port-base",
            str(ports[0]),
            "--concurrency-per-gpu",
            str(limit),
            "--worker",
            folder.name,
            "--lock-fd",
            str(lock.fileno()),
        ]
        with (folder / "runner.log").open("x") as log:
            child = subprocess.Popen(
                cmd,
                cwd=REPO,
                pass_fds=(lock.fileno(),),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    "OMP_NUM_THREADS": "1",
                    "TOKENIZERS_PARALLELISM": "false",
                    "HF_HUB_OFFLINE": "1",
                    "MMPROLONG_JUDGE_ONLINE": "0",
                },
                start_new_session=True,
            )
        save(root / "latest.json", {"folder": folder.name, "pid": child.pid})
        print(f"PID {child.pid} | GPU {gpus} | {limit} requests/GPU")
        print("tail -F", folder / "runner.log")
        print("Report", folder / "report/summary.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "watch", "status", "check"))
    parser.add_argument("--batch", choices=("5000", "remaining"), default="5000")
    parser.add_argument("--gpus", default="6,7")
    parser.add_argument("--port-base", type=int, default=25266)
    parser.add_argument("--concurrency-per-gpu", type=int, default=128)
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Follow the background log until completion",
    )
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = REMAINING if args.batch == "remaining" else ROOT
    if args.action in ("status", "watch"):
        return _watch(root, args.action == "watch")
    try:
        gpus = list(map(int, args.gpus.split(",")))
    except ValueError:
        parser.error("Expected two GPU indices")
    ports = [args.port_base, args.port_base + 1]
    limit = args.concurrency_per_gpu
    if len(gpus) != 2 or len(set(gpus)) != 2 or min(gpus) < 0:
        parser.error("Expected two distinct nonnegative GPU indices")
    if not 1024 <= ports[0] < ports[1] <= 65535 or not 1 <= limit <= 256:
        parser.error(
            "Expected two valid ports and 1 to 256 concurrent requests per GPU"
        )
    if args.action == "check":
        _prepare(root)
        print(f"CPU check OK | GPUs {gpus}, ports {ports}, {limit} requests/GPU")
        return
    if args.worker is None:
        _start(root, gpus, ports, limit)
        if args.watch and not (root / "DONE").exists():
            _watch(root, True)
        return
    if (
        args.lock_fd is None
        or not args.worker.startswith("run_")
        or Path(args.worker).name != args.worker
        or not os.path.samestat(os.fstat(args.lock_fd), (root / ".lock").stat())
    ):
        parser.error("Invalid worker invocation")
    with os.fdopen(args.lock_fd, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = root / args.worker
        try:
            _run(root, folder, gpus, ports, limit)
        except BaseException:
            (folder / "FAILED").write_text(traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
