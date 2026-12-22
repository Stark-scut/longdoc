"""Run two full Locator evaluations with a single managed NVIDIA ColEmbed server."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from agent.documents import select_cases
from agent.evaluation import verify
from agent.launcher import check_gpus, cleanup_guard, gpu_ports, interrupt_handler, port_available
from agent.logging import read, sha
from agent.retrieval import check_service, load_index
from .compare_locator_v2 import verify_cohort


REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO.parent
AB_VARIANTS = {
    "A": ("--reserve-store-round", "--locator-prompt", "locator_v2.txt"),
    "B": ("--reserve-store-round", "--locator-prompt", "locator_v3.txt", "--show-unread-candidates"),
}


def plan(args, variants=AB_VARIANTS):
    ids, _ = gpu_ports(f"{args.gpus_a},{args.gpus_b},{args.retrieval_gpu}", None, True)
    if len(ids) != 5 or len(args.gpus_a.split(",")) != 2 or args.concurrency < 1:
        raise ValueError("Specify two GPUs per experiment and positive per-GPU concurrency")
    ports = [args.base_port + gpu for gpu in ids]
    if min(ports) < 1 or max(ports) > 65535:
        raise ValueError("Invalid port range")
    data = Path(os.getenv("DATA_DIR", WORKSPACE / "aaai_commit/data/mmlongbench")).resolve()
    model = Path(os.getenv("MODEL_PATH", WORKSPACE.parent / "models/Qwen3.5-9B")).resolve()
    encoder = Path(os.getenv("COLEMBED_MODEL_DIR", WORKSPACE.parent / "models/nemotron-colembed-vl-4b-v2")).resolve()
    index = Path(os.getenv("COLEMBED_INDEX_DIR", REPO / "output/agent/indexes/nemotron_colembed_vl_4b_v2")).resolve()
    for path in (model, encoder):
        if not (path / "config.json").is_file():
            raise ValueError(f"Missing model config in {path}")
    verify_cohort(select_cases(data / "samples.json", answerable_only=True))
    url = f"http://127.0.0.1:{ports[-1]}"
    service = {"url": url, "index_id": load_index(index, backend="transformers")["index_id"]}
    server = [sys.executable, "-u", "-m", "evaluations.agent.serve_colembed", "--backend", "nvidia",
              "--index-dir", str(index), "--model-dir", str(encoder), "--port", str(ports[-1]),
              "--gpu-cache-gib", "2"]
    common = ["bash", "evaluations/agent/run_colembed_a100.sh", "--reasoner-v5c",
              "--initial-search", "--thinking", "--locator-thinking-token-budget", "4096",
              "--locator-max-tokens", "8192", "--max-rounds", "15", "--controller-final-reasoner",
              "--gpu-memory-utilization", "0.90"]
    jobs = {}
    for slot, (name, flags) in enumerate(variants.items()):
        start = 2 * slot
        if args.recover and name != args.recover:
            continue
        env = dict(os.environ, PYTHON=sys.executable, DATA_DIR=str(data), MODEL_PATH=str(model),
                   COLEMBED_BACKEND="nvidia", COLEMBED_INDEX_DIR=str(index), COLEMBED_URL=url,
                   CUDA_DEVICE_ORDER="PCI_BUS_ID", VLLM_USE_V2_MODEL_RUNNER="0",
                   OUTPUT_DIR=str(args.output_dir / name), CONCURRENCY=str(args.concurrency),
                   GPU_IDS=",".join(map(str, ids[start:start + 2])))
        command = common + ["--ports", ",".join(map(str, ports[start:start + 2])), *flags]
        if args.recover:
            env["COLEMBED_RECONNECT_SECONDS"] = "900"
        jobs[name] = (command, env)
    return ids, ports, service, server, jobs


def launch(command, env, log):
    with log.open("w") as handle:
        proc = subprocess.Popen(command, env=env, cwd=REPO, stdout=handle, stderr=subprocess.STDOUT,
                                start_new_session=True)
    print(f"PID {proc.pid} | {log}")
    return proc


def wait_for_retriever(proc, log, service):
    deadline = time.monotonic() + 600
    while proc.poll() is None and time.monotonic() < deadline:
        if f"Ready on {service['url']};" in log.read_text(errors="replace"):
            check_service(service)
            return
        time.sleep(1)
    raise RuntimeError(f"ColEmbed failed to start within 600 seconds. See {log}")


def progress(root, names):
    for name in names:
        path = root / name / "summary.json"
        if path.is_file():
            summary = json.loads(path.read_text())
            status = f"{summary['processed']}/{summary['total']} scored={summary['scored']} errors={summary['errors']}"
            if summary["run_finished"]:
                status += f" ACC={summary['accuracy']:.2%}"
            print(f"{name} | {status}")


def try_lock(handle):
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def prepare_recovery(root, name, job):
    """Preserve an unused old snapshot before preparing workers capable of reconnecting."""
    folder = root / name
    if not (folder / "run_config.json").exists():
        return
    with (folder / ".run.lock").open("a") as handle:
        if not try_lock(handle):
            raise ValueError(f"{name} is already running")
        command, env = job
        plan = json.loads(subprocess.check_output(command + ["--dry-run"], cwd=REPO, env=env))
        run = read(folder / "run_config.json")
        verify(folder, run, plan["config"])
        verify_cohort(read(folder / "snapshot/inputs/cases.json"))
        if "COLEMBED_RECONNECT_SECONDS" in (folder / "snapshot/agent/retrieval.py").read_text():
            return
        backup = root / f"{name}.before_recovery"
        if backup.exists() or set(p.name for p in folder.iterdir()) != {".run.lock", "run_config.json", "snapshot"}:
            raise ValueError(f"Cannot replace a started run or existing backup for {name}")
        for path, digest in run["snapshot_files"].items():
            if path.startswith("agent/") and path not in ("agent/launcher.py", "agent/retrieval.py"):
                if sha(REPO / path) != digest:
                    raise ValueError(f"Agent code differs from the original snapshot: {path}")
        folder.rename(backup)
        print(f"Preserved the unused preflight snapshot at {backup}")


def supervise(root, gpu, service, server, jobs, *, pair_lock=None):
    children = {}
    failed = False
    server_suffix = "" if pair_lock is None else ".recover_" + next(iter(jobs))
    log = root / f"colembed{server_suffix}.log"
    job_logs = {name: root / (f"{name}.recover.log" if pair_lock is not None else f"{name}.log") for name in jobs}
    server_env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu))
    retriever = None

    def start_retriever():
        nonlocal retriever
        if pair_lock is not None:
            check_gpus([gpu])
        print(f"Starting ColEmbed on GPU {gpu} at {service['url']}")
        retriever = launch(server, server_env, log)
        wait_for_retriever(retriever, log, service)

    try:
        if pair_lock is not None and not try_lock(pair_lock):
            check_service(service)
            print(f"Using the running pair's ColEmbed at {service['url']}")
        else:
            start_retriever()
        for name, (command, env) in jobs.items():
            print(f"Starting {name} | GPUs {env['GPU_IDS']} | concurrency per GPU {env['CONCURRENCY']}")
            children[name] = launch(command, env, job_logs[name])
        next_update = 0
        while children:
            if retriever is not None and retriever.poll() is not None:
                raise RuntimeError(f"ColEmbed exited during evaluation. See {log}")
            for name, proc in list(children.items()):
                if proc.poll() is not None:
                    failed |= proc.returncode != 0
                    print(f"{name} exited with status {proc.returncode}. See {job_logs[name]}")
                    progress(root, [name])
                    del children[name]
            # The original pair owns the lock until its retriever has stopped.
            # Never stop its server, even when this recovery is interrupted.
            if children and retriever is None and try_lock(pair_lock):
                print("Original pair exited. Taking over retrieval on the same GPU and port.")
                start_retriever()
            if time.monotonic() >= next_update:
                progress(root, children)
                next_update = time.monotonic() + 60
            if children:
                time.sleep(1)
    finally:
        with cleanup_guard():
            # Each Agent launcher handles TERM and reaps its own workers and vLLM process groups.
            for proc in children.values():
                if proc.poll() is None:
                    proc.terminate()
            for proc in children.values():
                proc.wait()
            if retriever is not None and retriever.poll() is None:
                retriever.terminate()
                try:
                    retriever.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    retriever.kill()
                    retriever.wait()
            if retriever is not None:
                print("ColEmbed stopped.")
    return int(failed)


def main(*, variants=AB_VARIANTS, default_gpus=("0,3", "4,5"), base_port=18100, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    first, second = variants
    parser.add_argument("--gpus-" + first.lower(), dest="gpus_a", default=default_gpus[0])
    parser.add_argument("--gpus-" + second.lower(), dest="gpus_b", default=default_gpus[1])
    parser.add_argument("--retrieval-gpu", type=int, default=6)
    parser.add_argument("--base-port", type=int, default=base_port, help="Each port is this value plus the GPU index")
    parser.add_argument("--concurrency", type=int, default=24, help="Maximum concurrent questions per GPU")
    parser.add_argument("--recover", choices=list(variants), help="Restart only one failed job, sharing the other job's retriever")
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    root = args.output_dir = args.output_dir.resolve()
    os.environ.setdefault("AGENT_GPU_WAIT_SECONDS", "180")
    try:
        ids, ports, service, server, jobs = plan(args, variants)
        if args.dry_run:
            plans = {"retriever": {"gpu": ids[-1], "command": server}}
            for name, (command, env) in jobs.items():
                plans[name] = json.loads(subprocess.check_output(command + ["--dry-run"], cwd=REPO, env=env))
            print(json.dumps(plans, indent=2))
            return 0
        root.mkdir(parents=True, exist_ok=True)
        detached = signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
        lock_name = f".recover_{args.recover}.lock" if args.recover else ".pair.lock"
        with (root / lock_name).open("a") as lock, interrupt_handler():
            if detached:
                signal.signal(signal.SIGHUP, signal.SIG_IGN)
            if not try_lock(lock):
                raise ValueError(f"Another launcher holds {lock.name}")
            if args.prepare_only:
                if args.recover:
                    raise ValueError("Use --dry-run to inspect a recovery without starting it")
                for command, env in jobs.values():
                    subprocess.run(command + ["--prepare-only"], cwd=REPO, env=env, check=True)
                return 0
            selected = {first: slice(0, 2), second: slice(2, 4), None: slice(None)}[args.recover]
            check_gpus(ids[selected])
            for port in ports[selected]:
                if not port_available(port):
                    raise ValueError(f"Port {port} unavailable. Choose another --base-port")
            if args.recover:
                prepare_recovery(root, args.recover, jobs[args.recover])
                with (root / ".pair.lock").open("a") as pair_lock:
                    return supervise(root, ids[-1], service, server, jobs, pair_lock=pair_lock)
            return supervise(root, ids[-1], service, server, jobs)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
