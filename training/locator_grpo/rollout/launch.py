"""Run full DocScope rollouts on independent vLLM replicas and one local ColEmbed GPU."""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx

from agent import launcher
from agent.logging import atomic, read, stamp
from training.locator_grpo import data

from . import dataset, progress, verify, worker
from .retrieval import verify_initial


def arguments(argv):
    p = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="The shell wrapper also supports --cpu-test and --score --help as the first argument.",
    )
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and service plan offline",
    )
    modes.add_argument("--verify", action="store_true", help="Recheck every trajectory offline")
    modes.add_argument("--status", action="store_true", help="Print the latest status from disk")
    modes.add_argument("--nohup", action="store_true", help="Start or resume in the background")
    modes.add_argument("--foreground", action="store_true", help="Start or resume in this terminal")
    p.add_argument("--output", type=Path, default=dataset.DEFAULT_OUTPUT, help="Run directory")
    p.add_argument(
        "--gpus",
        nargs="+",
        type=int,
        default=list(range(7)),
        help="Physical Agent GPU IDs",
    )
    p.add_argument("--search-gpu", type=int, default=7, help="Physical ColEmbed GPU ID")
    p.add_argument(
        "--port",
        type=int,
        default=19080,
        help="First Agent port. Search uses the immediately following port after all replicas",
    )
    p.add_argument("--rollouts", type=int, default=8, choices=range(1, 9), help="Samples per question")
    p.add_argument("--concurrency", type=int, default=48, help="Active trajectories per GPU")
    p.add_argument("--batch-size", type=int, default=8, help="ColEmbed maximum same-document batch")
    p.add_argument("--cache-gib", type=float, default=12.0, help="ColEmbed page-vector cache")
    p.add_argument("--wait-ms", type=int, default=20, help="ColEmbed microbatch wait")
    p.add_argument(
        "--retries",
        type=int,
        default=1,
        help="Additional attempts per technical failure",
    )
    args = p.parse_args(argv)
    ids = [*args.gpus, args.search_gpu]
    if min(ids) < 0 or len(set(ids)) != len(ids):
        p.error("Use distinct nonnegative Agent and search GPU IDs")
    if not 1 <= args.port <= 65535 - len(args.gpus) or args.concurrency < 1 or args.retries < 0:
        p.error("Invalid port range, concurrency or retries")
    if not 0 < args.cache_gib < float("inf") or not 1 <= args.batch_size <= 32 or not 0 <= args.wait_ms <= 1000:
        p.error("Invalid retrieval cache, batch size or wait time")
    args.output = args.output.expanduser().resolve()
    return args


@dataclass
class Service:
    name: str
    gpu: int
    port: int
    command: list


def services(args, index_id, index):
    search = args.port + len(args.gpus)
    cmd = [
        sys.executable,
        "-B",
        "-u",
        "-m",
        "training.locator_grpo.rollout.retrieval",
        "--output",
        str(args.output),
        "--index-dir",
        str(index),
        "--port",
        str(search),
        "--batch-size",
        str(args.batch_size),
        "--wait-ms",
        str(args.wait_ms),
        "--cache-gib",
        str(args.cache_gib),
    ]
    result = [Service("colembed", args.search_gpu, search, cmd)]
    for n, gpu in enumerate(args.gpus):
        port = args.port + n
        cfg = worker.config(port, search, index_id)
        cmd = launcher.server_command(cfg, port, args.concurrency)
        result.append(Service(f"agent{gpu}", gpu, port, cmd))
    return result


def status(root, state, **extra):
    atomic(
        root / "run_status.json",
        dict(status=state, pid=os.getpid(), updated_at=stamp(), **extra),
    )


def start(s, root, cache):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(s.gpu),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        TRITON_CACHE_DIR=str(cache / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
        VLLM_CACHE_ROOT=str(cache / "vllm"),
        PYTHONUNBUFFERED="1",
        LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:" + os.environ.get("LIBRARY_PATH", ""),
    )
    for name in (
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "NPROC_PER_NODE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "LOCAL_WORLD_SIZE",
    ):
        env.pop(name, None)
    with (root / "servers" / (s.name + ".log")).open("a") as log:
        print(stamp(), s.command, file=log, flush=True)
        return subprocess.Popen(
            s.command,
            env=env,
            cwd=data.R,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )


def health(client, port, index_id):
    response = client.get(f"http://127.0.0.1:{port}/health")
    response.raise_for_status()
    info = response.json()
    if info.get("index_id") != index_id or not info.get("ready"):
        raise RuntimeError("ColEmbed health or index mismatch")
    return info["metrics"]


def wait_ready(client, plan, index_id, check):
    deadline = time.monotonic() + 2400
    pending = list(plan)
    while pending:
        check()
        for s in pending.copy():
            try:
                if s == plan[0]:
                    health(client, s.port, index_id)
                else:
                    response = client.get(f"http://127.0.0.1:{s.port}/v1/models")
                    response.raise_for_status()
                    if "longdoc-qwen35" not in {m["id"] for m in response.json()["data"]}:
                        raise RuntimeError(f"Unexpected model on port {s.port}")
            except httpx.HTTPError:
                continue
            pending.remove(s)
            print(f"{s.name} ready on 127.0.0.1:{s.port}", flush=True)
        if time.monotonic() > deadline:
            raise TimeoutError(f"Waiting for {[s.name for s in pending]}. Check servers/*.log")
        if pending:
            time.sleep(1)


def generate(args, plan, rows, manifest, done):
    out = args.output
    index_id = manifest["index_id"]
    jobs = {}

    def check():
        for name, proc in jobs.items():
            if proc.poll() is not None:
                raise RuntimeError(f"{name} exited. Inspect {out}/servers/{name}.log")

    def metrics():
        try:
            return health(client, plan[0].port, index_id)
        except httpx.HTTPError as exc:
            # A missing metrics sample must not discard hundreds of active
            # sessions. The process and index checks still fail closed.
            print(f"ColEmbed metrics temporarily unavailable ({exc})", flush=True)
            return {"unavailable": type(exc).__name__}

    (out / "servers").mkdir(exist_ok=True)
    with (
        tempfile.TemporaryDirectory(prefix="docscope_rollout_") as tmp,
        httpx.Client(trust_env=False, timeout=5) as client,
    ):
        try:
            for s in plan:
                jobs[s.name] = start(s, out, Path(tmp) / s.name)
                print(f"Started {s.name} GPU {s.gpu}, PID {jobs[s.name].pid}, log {out}/servers/{s.name}.log")
            atomic(
                out / "runtime.json",
                {
                    "started_at": stamp(),
                    "concurrency": args.concurrency,
                    "services": [dict(vars(s), pid=jobs[s.name].pid) for s in plan],
                },
            )
            print("Checking DocScope images and loading OCR while the servers initialize.")
            docs = data.documents(manifest)
            wait_ready(client, plan, index_id, check)
            cache = verify_initial(out, rows, manifest)
            if cache["settings"] != read(out / "manifest.json")["retrieval"]:
                raise ValueError("Unexpected retrieval settings")
            print(
                f"Ready. ColEmbed effective batch {cache['effective_batch_size']}, {len(cache['hits'])} initial rankings."
            )
            status(out, "running")
            progress.dispatch(
                args,
                rows,
                docs,
                index_id,
                cache["hits"],
                done,
                check=check,
                metrics=metrics,
            )
        finally:
            with launcher.cleanup_guard():
                launcher.stop_groups(list(jobs.values()), signal.SIGTERM, 20)


@contextmanager
def locked(root):
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Already running: {root}") from exc
        yield


def check_resources(plan):
    for s in plan:
        if not launcher.port_available(s.port):
            raise RuntimeError(f"Port {s.port} occupied. Select a different --port range.")
    launcher.check_gpus([s.gpu for s in plan])


def detach(args, argv):
    root = args.output
    cmd = [
        "nohup",
        sys.executable,
        "-B",
        "-u",
        "-m",
        "training.locator_grpo.rollout.launch",
        *["--foreground" if x == "--nohup" else x for x in argv],
    ]
    with (root / "launcher.log").open("a") as log:
        p = subprocess.Popen(
            cmd,
            cwd=data.R,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(f"Supervisor PID {p.pid}. Follow with\ntail -f {root}/launcher.log")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = arguments(argv)
    root = args.output
    if args.status:
        for name in ("run_status", "progress", "summary"):
            path = root / (name + ".json")
            if path.exists():
                print(json.dumps(read(path), indent=2, ensure_ascii=False))
        if not (root / "run_status.json").is_file():
            raise ValueError(f"No rollout status in {root}")
        return
    rows, manifest, index = dataset.load()
    if args.verify:
        verify.check(root, rows, manifest)
        return
    contract = dataset.identity(args, rows, manifest)
    plan = services(args, manifest["index_id"], index)
    print(
        f"OUTPUT={root}\nDocScope {len(rows)} questions x {args.rollouts} = {contract['total']} trajectories, "
        f"{len(manifest['documents'])} PDFs. Original Qwen3.5-9B Locator + Reasoner, no Judge.\n"
        f"Agent GPUs {args.gpus}, {args.concurrency} slots each, {len(args.gpus) * args.concurrency} total. "
        f"Local ColEmbed GPU {args.search_gpu}, ports {args.port}..{plan[0].port}."
    )
    if args.dry_run:
        if (root / "manifest.json").exists() and read(root / "manifest.json") != contract:
            raise ValueError("Incompatible output manifest. Use a fresh --output.")
        print(f"CPU metadata verified. Index {index}. No GPU or network checks.")
        return
    root.mkdir(parents=True, exist_ok=True)
    with locked(root):
        dataset.prepare(root, rows, contract)
        if args.nohup:
            if not (root / "summary.json").exists() or not read(root / "summary.json")["complete"]:
                check_resources(plan)
        else:
            with launcher.interrupt_handler():
                signal.signal(signal.SIGHUP, signal.SIG_IGN)
                try:
                    (root / "supervisor.pid").write_text(f"{os.getpid()}\n")
                    status(root, "checking")
                    done = verify.scan(root, rows, args.rollouts)
                    print(
                        f"Found {len(done)} verified trajectories, {contract['total'] - len(done)} remaining."
                    )
                    if len(done) < contract["total"]:
                        check_resources(plan)
                        status(root, "starting")
                        generate(args, plan, rows, manifest, done)
                    status(root, "verifying")
                    summary = verify.finish(root, rows, manifest)
                    if not summary["complete"]:
                        raise RuntimeError(
                            f"{summary['pending']} technical failures left. Restart with the same command."
                        )
                    status(root, "finished")
                    print(f"Verified {summary['total']} trajectories. Saved {root}/merged.jsonl")
                except KeyboardInterrupt:
                    status(root, "interrupted")
                    raise
                except Exception as exc:
                    status(root, "failed", error=str(exc))
                    raise
    if args.nohup:
        detach(args, argv)


if __name__ == "__main__":
    main()
