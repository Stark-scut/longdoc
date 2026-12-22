"""Run pending MMProLong image questions when GPUs 0 through 5 are all idle."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from . import gpu_wait, progress, remaining_inputs, rollout, unanswerable_inputs
from .pilot_store import save
from .remaining_inputs import CARDS
from .structure.measure import REPO
from .throughput import servers
from .throughput.inputs import N

MODULE = "training.mmprolong_grpo.remaining_rollout"
GPUS = list(range(CARDS))
LIMIT = 128
INFLIGHT = LIMIT // N
BATCHES = {"t1": remaining_inputs, "u": unanswerable_inputs}


def _cancelled(folder):
    if (folder / "STOP_WAIT").exists() or (folder.parent / "STOP_WAIT").exists():
        raise gpu_wait.WaitCancelled("Cancelled before launching any servers")


def _stop_wait(root):
    if not (root / "latest.json").exists() or not progress._active(root):
        print("No active wait.")
        return
    folder = root / json.loads((root / "latest.json").read_text())["folder"]
    # Serialize this decision with the final launch veto. Never signal a PID.
    with (folder / ".gate").open("a") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        if (folder / "LAUNCHING").exists() or (root / "DONE").exists():
            print("Past the waiting stage. No action taken.")
            return
        (folder / "STOP_WAIT").touch()
        print("Cancellation requested for", folder.name)


def _worker(folder, ports, *, batch="t1"):
    def preparing(done, total):
        _cancelled(folder)
        print(f"Preparing images {done}/{total}", flush=True)

    try:
        _cancelled(folder)
        print("Checking inputs and existing checkpoints.", flush=True)
        store = BATCHES[batch].load(folder.parent, prepare=True, progress=preparing)
        todo = store.pending()
        if not todo:
            if not store.done.exists():
                store.export()
            print("All questions complete.", store.final)
            return
        _cancelled(folder)
        store.initialize()
        save(folder / "pending.json", {"pending": len(todo)})
        print(f"{len(todo)} questions pending x {N} draws.", flush=True)

        def before_launch(devices):
            with (folder / ".gate").open("a") as gate:
                fcntl.flock(gate, fcntl.LOCK_EX)
                _cancelled(folder)
                if tuple(devices[g]["uuid"] for g in GPUS) != ids:
                    raise servers.LaunchUnavailable("GPU identity changed")
                (folder / "LAUNCHING").touch(exist_ok=False)

        while True:
            ids = gpu_wait.wait_until_idle(GPUS, ports, folder)
            try:
                rollout._run(
                    store,
                    todo,
                    folder,
                    GPUS,
                    ports,
                    LIMIT,
                    INFLIGHT,
                    before_launch=before_launch,
                )
                return
            except servers.LaunchUnavailable as exc:
                print(f"Restarting the full idle window. {exc}", flush=True)
    except gpu_wait.WaitCancelled as exc:
        (folder / "CANCELLED").write_text(str(exc) + "\n")
        print(exc, flush=True)
    except BaseException:
        (folder / "FAILED").write_text(traceback.format_exc())
        raise


def _launch(root, ports, *, batch="t1"):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("A waiter or rollout is already running. Use status.")
            return
        if (root / "DONE").exists():
            return progress.status(root)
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
            batch,
            "--port-base",
            str(ports[0]),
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
                env={
                    **os.environ,
                    "HF_HUB_OFFLINE": "1",
                    "TOKENIZERS_PARALLELISM": "false",
                    "OMP_NUM_THREADS": "1",
                    "MMPROLONG_JUDGE_ONLINE": "0",
                },
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        save(
            root / "latest.json",
            {
                "folder": folder.name,
                "pid": proc.pid,
                "total": BATCHES[batch].COUNT,
                "batch": batch,
                "gpus": GPUS,
                "wait_for_idle": True,
            },
        )
        print(
            f"Background PID {proc.pid} | GPUs {GPUS} | ports {ports} | wait for 5 min idle"
        )
        print(f"{INFLIGHT} requests x {N} draws = {LIMIT} sequences/GPU")
        print(f"{sys.executable} -B -m {MODULE} watch --batch {batch}")
        print("Output", root / "rollouts.jsonl")
        print("tail -F", folder / "runner.log")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "action", choices=("start", "check", "status", "watch", "stop-wait")
    )
    cli.add_argument("--port-base", type=int, default=25360)
    cli.add_argument(
        "--batch",
        choices=BATCHES,
        default="t1",
        help="t1: remaining answerable questions, u: native unanswerable questions",
    )
    cli.add_argument(
        "--watch", action="store_true", help="Follow the detached job after start"
    )
    cli.add_argument("--worker", help=argparse.SUPPRESS)
    cli.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    args = cli.parse_args()
    source = BATCHES[args.batch]
    root = source.ROOT
    if args.action in ("status", "watch"):
        return progress.status(root, watch=args.action == "watch")
    if args.action == "stop-wait":
        return _stop_wait(root)
    ports = list(range(args.port_base, args.port_base + CARDS))
    if min(ports) < 1024 or max(ports) > 65535:
        cli.error("invalid port range")
    if args.action == "check":
        store = source.load(root)
        pending = len(store.pending())
        print(
            f"CPU check OK | {len(store.rows)} questions | {pending} pending x {N} = {pending * N} draws"
        )
        print(
            f"GPUs {GPUS} | ports {ports} | {INFLIGHT} requests x {N} draws = {LIMIT} sequences/GPU"
        )
        return
    if args.worker is None:
        _launch(root, ports, batch=args.batch)
        if args.watch and not (root / "DONE").exists():
            progress.status(root, watch=True)
        return
    if (
        args.lock_fd is None
        or not args.worker.startswith("run_")
        or Path(args.worker).name != args.worker
        or not os.path.samestat(os.fstat(args.lock_fd), (root / ".lock").stat())
    ):
        cli.error("invalid worker invocation")
    with os.fdopen(args.lock_fd, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _worker(root / args.worker, ports, batch=args.batch)


if __name__ == "__main__":
    main()
