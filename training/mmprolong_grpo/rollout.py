"""User-launched two-replica MMProLong T1 pilot. Only start can launch GPU jobs."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path

import httpx

from . import batch_inputs
from .pilot_inputs import FOLDER, load_pilot
from .pilot_store import Store, identity, save
from .progress import bar, estimate, status
from .structure.measure import REPO
from .throughput import servers
from .throughput.bench import _send
from .throughput.inputs import N, request
from .throughput.metrics import Monitor

ROOT = REPO / "output/mmprolong_grpo/pilot1000_image_v1"
MODULE = "training.mmprolong_grpo.rollout"


def _generate(client, port, alias, row):
    body = json.dumps(request(row, alias), separators=(",", ":")).encode()
    start = time.monotonic()
    reply = _send(client, port, body)
    return reply, time.monotonic() - start


def _dispatch(stack, store, todo, folder, gpus, ports, alias, inflight, procs):
    """Bound outstanding HTTP questions independently of server sequence slots."""
    futures = {}
    lanes = {}
    remaining = Counter()
    for j, (gpu, port) in enumerate(zip(gpus, ports, strict=True)):
        client = stack.enter_context(
            httpx.Client(trust_env=False, timeout=httpx.Timeout(900, connect=10))
        )
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=inflight))
        indices = [i for i in todo if i % len(gpus) == j]
        remaining[gpu] = len(indices)
        lanes[gpu] = (pool, client, port, iter(indices))

    def submit(gpu):
        pool, client, port, indices = lanes[gpu]
        i = next(indices, None)
        if i is not None:
            task = pool.submit(_generate, client, port, alias, store.rows[i])
            futures[task] = (gpu, i)

    total = len(store.rows)
    previous = total - len(todo)
    completed = Counter()
    counts = Counter()
    start = time.monotonic()
    last = start
    for gpu in gpus:
        for _ in range(inflight):
            submit(gpu)
    while futures:
        ready, _ = wait(futures, timeout=5, return_when=FIRST_COMPLETED)
        for task in ready:
            gpu, i = futures.pop(task)
            try:
                reply, latency = task.result()
                counts.update(store.commit(i, gpu, alias, reply, latency))
            except Exception as exc:
                raise RuntimeError(
                    f"GPU {gpu} row {i} qid={store.rows[i]['qid']} failed"
                ) from exc
            completed[gpu] += 1
            remaining[gpu] -= 1
            submit(gpu)
            n = completed.total()
            now = time.monotonic()
            if n == 1 or n % 20 == 0 or n == len(todo) or now - last >= 5:
                last = now
                elapsed = now - start
                eta = estimate(remaining, completed, elapsed)
                progress = {
                    "completed": previous + n,
                    "total": total,
                    "resumed": previous,
                    "new_by_gpu": dict(completed),
                    "remaining_by_gpu": dict(remaining),
                    "seconds": round(elapsed, 2),
                    "eta_s": eta,
                    "rollouts_min": round(n * N * 60 / elapsed, 2),
                    **counts,
                }
                save(folder / "progress.json", progress)
                print(
                    bar(previous + n, total, progress["rollouts_min"], eta)
                    + f" | {counts['length_stops']} truncated this attempt",
                    flush=True,
                )
        if any(p.poll() is not None for p in procs):
            raise RuntimeError("A dedicated server exited. See gpu*.log.")


def _run(store, todo, folder, gpus, ports, limit, inflight=None, *, before_launch=None):
    inflight = limit // N if inflight is None else inflight
    alias = "mmprolong-pilot-" + folder.name
    save(
        folder / "run.json",
        {
            "pid": os.getpid(),
            "run_id": store.config["run_id"],
            "alias": alias,
            "gpus": gpus,
            "ports": ports,
            "max_num_seqs": limit,
            "inflight_per_gpu": inflight,
            "n": N,
            "total": len(store.rows),
            "pending": len(todo),
        },
    )
    print(
        f"Starting {len(todo)} questions x {N}, {inflight} questions/GPU on {gpus}, "
        f"server limit {limit} sequences/GPU",
        flush=True,
    )
    # On error, stop our replicas before waiting for in-flight HTTP threads.
    with (
        ExitStack() as stack,
        servers.replicas(
            folder,
            gpus,
            ports,
            alias,
            limit=limit,
            lock_dir=FOLDER.parent,
            before_launch=before_launch,
        ) as procs,
        Monitor(ports, folder / "metrics.jsonl") as monitor,
    ):
        _dispatch(stack, store, todo, folder, gpus, ports, alias, inflight, procs)
    save(folder / "metrics_summary.json", monitor.summary())
    print("DONE", store.export(), store.final, flush=True)


def _load(root, verify_images=True, *, batch=1000):
    loader = {1000: load_pilot, 4000: batch_inputs.load_batch}[batch]
    rows, meta = loader(verify_images=verify_images)
    if len(rows) != batch:
        raise ValueError("Selected batch has the wrong number of questions")
    return Store(root, rows, identity(rows, meta))


def _launch(root, gpus, ports, limit, inflight, *, batch=1000):
    root.mkdir(parents=True, exist_ok=True)
    # The child inherits this open file description, so there is no lock handoff gap.
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Pilot already running. Use status.")
            return
        store = _load(root, batch=batch)
        todo = store.pending()
        if not todo:
            if not store.done.exists():
                store.export()
            return status(root)
        servers.preflight(gpus, ports)
        store.initialize()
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
            str(batch),
            "--root",
            str(root),
            "--gpus",
            ",".join(map(str, gpus)),
            "--port-base",
            str(ports[0]),
            "--max-num-seqs",
            str(limit),
            "--inflight-per-gpu",
            str(inflight),
            "--worker",
            folder.name,
            "--lock-fd",
            str(lock.fileno()),
        ]
        with (folder / "runner.log").open("x") as log:
            proc = subprocess.Popen(
                cmd,
                cwd=REPO,
                pass_fds=(lock.fileno(),),
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        save(
            root / "latest.json",
            {"folder": folder.name, "pid": proc.pid, "total": batch, "gpus": gpus},
        )
        print(
            f"PID {proc.pid} | GPUs {gpus} | {limit} sequences/GPU | {inflight} questions/GPU | {len(todo)} pending x {N}"
        )
        print(f"{sys.executable} -B -m {MODULE} watch --batch {batch} --root {root}")
        print("tail -F", folder / "runner.log")
        print("Output", store.final)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("start", "check", "status", "watch"))
    cli.add_argument(
        "--batch",
        type=int,
        choices=(1000, 4000),
        default=1000,
        help="Original 1000 or the separate 4000 new questions",
    )
    cli.add_argument("--gpus", default="6,7")
    cli.add_argument("--port-base", type=int, default=25166)
    cli.add_argument(
        "--max-num-seqs", type=int, choices=servers.SEQUENCE_LIMITS, default=128
    )
    cli.add_argument(
        "--inflight-per-gpu",
        type=int,
        help="HTTP questions per GPU, default max_num_seqs / 8",
    )
    cli.add_argument(
        "--root", type=Path, help="Override the selected batch's output directory"
    )
    cli.add_argument("--worker", help=argparse.SUPPRESS)
    cli.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    args = cli.parse_args()
    default_root = batch_inputs.ROOT if args.batch == 4000 else ROOT
    root = (args.root or default_root).resolve()
    if (
        root in (ROOT.resolve(), batch_inputs.ROOT.resolve())
        and root != default_root.resolve()
    ):
        cli.error("The selected output directory belongs to a different batch")
    if args.action in ("status", "watch"):
        return status(root, watch=args.action == "watch")
    try:
        gpus = list(map(int, args.gpus.split(",")))
    except ValueError:
        cli.error("expected two GPU indices, e.g. 6,7")
    if len(gpus) != 2 or len(set(gpus)) != 2 or min(gpus) < 0:
        cli.error("expected two distinct nonnegative GPU indices")
    ports = [args.port_base, args.port_base + 1]
    if min(ports) < 1024 or max(ports) > 65535:
        cli.error("invalid port range")
    limit = args.max_num_seqs
    inflight = limit // N if args.inflight_per_gpu is None else args.inflight_per_gpu
    if not 1 <= inflight <= 96:
        cli.error("expected 1 to 96 in-flight questions per GPU")
    if args.action == "check":
        store = _load(root, batch=args.batch)
        print(
            f"CPU check OK: {len(store.rows)} questions, {sum(len(r['pages']) for r in store.rows)} pages, "
            f"{len(store.rows) * N} draws, {len(store.pending())} questions pending. "
            f"GPUs {gpus}, ports {ports}, {inflight} requests x {N} per GPU, engine limit {limit}."
        )
        return
    if args.worker is None:
        return _launch(root, gpus, ports, limit, inflight, batch=args.batch)
    if (
        args.lock_fd is None
        or not args.worker.startswith("run_")
        or Path(args.worker).name != args.worker
        or not os.path.samestat(os.fstat(args.lock_fd), (root / ".lock").stat())
    ):
        cli.error("invalid worker invocation")
    with os.fdopen(args.lock_fd, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = root / args.worker
        try:
            store = _load(root, verify_images=False, batch=args.batch)
            _run(store, store.pending(), folder, gpus, ports, limit, inflight)
        except BaseException:
            (folder / "FAILED").write_text(traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
