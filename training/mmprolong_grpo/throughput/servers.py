"""Manage dedicated vLLM children for user-started rollouts and judging."""

import csv
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import httpx

from ..structure.measure import MODEL

LIMIT = 96
SEQUENCE_LIMITS = (96, 128, 192, 256, 384, 512)
MODEL_LEN = 8192


class LaunchUnavailable(RuntimeError):
    """The final resource check failed before any child was launched."""


def _query(gpus, query):
    result = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            ",".join(map(str, gpus)),
            query,
            "--format=csv,noheader,nounits",
        ],
        text=True,
        capture_output=True,
        timeout=25,
        check=True,
    )
    return [
        [x.strip() for x in row]
        for row in csv.reader(result.stdout.splitlines())
        if row
    ]


def preflight(gpus, ports):
    if any(
        not (MODEL / name).is_file()
        for name in ("config.json", "tokenizer.json", "model.safetensors.index.json")
    ):
        raise RuntimeError("Missing local Qwen3.5-9B files")
    weights = json.loads((MODEL / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    if not all((MODEL / n).is_file() for n in set(weights.values())):
        raise RuntimeError("Incomplete local model")
    cards = _query(
        gpus, "--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu"
    )
    active = _query(gpus, "--query-compute-apps=gpu_uuid,pid")
    if any(
        len(pair) != 2
        or not pair[0].startswith("GPU-")
        or len(pair[0]) <= 4
        or not pair[1].isdigit()
        for pair in active
    ):
        raise RuntimeError("Invalid GPU process query")
    occupied = {uuid for uuid, _ in active}
    result = {}
    for idx, uuid, name, total, free, util in cards:
        idx = int(idx)
        if uuid in occupied:
            raise RuntimeError(f"GPU {idx} busy with compute processes")
        if (
            not uuid.startswith("GPU-")
            or len(uuid) <= 4
            or int(total) < 46000
            or not int(total) * 0.95 <= int(free) <= int(total)
            or not 0 <= int(util) < 5
            or "A6000" not in name
        ):
            raise RuntimeError(
                f"GPU {idx} unavailable: {name} free={free}/{total}MiB util={util}%"
            )
        result[idx] = {
            "uuid": uuid,
            "name": name,
            "free_mib": int(free),
            "total_mib": int(total),
        }
    if (
        len(cards) != len(gpus)
        or set(result) != set(gpus)
        or len({r["uuid"] for r in result.values()}) != len(gpus)
    ):
        raise RuntimeError("Requested GPUs not available as distinct devices")
    for port in ports:
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError as exc:
                raise RuntimeError(
                    f"Port {port} unavailable. Use --port-base for a free range."
                ) from exc
    return result


def command(alias, port, *, limit=LIMIT, judge=False):
    media = (
        ['{"image":0,"video":0}']
        if judge
        else [
            '{"image":{"count":4,"width":1024,"height":1024},"video":0}',
            "--mm-processor-kwargs",
            '{"min_pixels":4096,"max_pixels":1048576}',
            "--mm-processor-cache-gb",
            "0",
        ]
    )
    return [
        sys.executable,
        "-B",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(MODEL),
        "--served-model-name",
        alias,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tensor-parallel-size",
        "1",
        "--dtype",
        "bfloat16",
        "--seed",
        "0",
        "--gpu-memory-utilization",
        "0.90",
        "--max-model-len",
        str(MODEL_LEN),
        "--max-num-seqs",
        str(limit),
        "--max-num-batched-tokens",
        "4096",
        "--limit-mm-per-prompt",
        *media,
        "--chat-template-content-format",
        "openai",
        "--default-chat-template-kwargs",
        '{"enable_thinking":false}',
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
        "--mamba-cache-mode",
        "align",
        "--reasoning-parser",
        "qwen3",
        "--disable-custom-all-reduce",
        "--enforce-eager",
    ]


def _wait(procs, ports, alias, timeout):
    deadline = time.monotonic() + timeout
    waiting = set(ports)
    with httpx.Client(trust_env=False, timeout=3) as client:
        while waiting:
            if any(p.poll() is not None for p in procs):
                raise RuntimeError(
                    "Dedicated server exited during startup. Check gpu*.log."
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Server startup timed out on {sorted(waiting)}")
            for port in list(waiting):
                try:
                    reply = client.get(f"http://127.0.0.1:{port}/v1/models")
                except httpx.HTTPError:
                    continue
                if reply.status_code == 200:
                    if alias not in [m["id"] for m in reply.json()["data"]]:
                        raise RuntimeError(
                            f"Unexpected service at {port}, refusing to send data"
                        )
                    waiting.remove(port)
                    print("Ready", port, flush=True)
            if waiting:
                time.sleep(2)


def _stop(procs):
    # No PID files, port lookups, or name-based kills. Each child owns its session.
    for sig, seconds in ((signal.SIGTERM, 25), (signal.SIGKILL, 5)):
        groups = set()
        for p in procs:
            try:
                os.killpg(p.pid, sig)
                groups.add(p.pid)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + seconds
        while groups and time.monotonic() < deadline:
            for p in procs:
                p.poll()
            for group in list(groups):
                try:
                    os.killpg(group, 0)
                except ProcessLookupError:
                    groups.remove(group)
            if groups:
                time.sleep(0.25)
        if not groups:
            return
    raise RuntimeError(f"Inspect lingering dedicated server groups {groups}")


@contextmanager
def replicas(
    root: Path,
    gpus,
    ports,
    alias,
    *,
    limit=LIMIT,
    lock_dir=None,
    judge=False,
    before_launch=None,
):
    def interrupted(*_):
        raise KeyboardInterrupt

    procs = []
    with ExitStack() as stack:
        for gpu in sorted(gpus):
            lock = stack.enter_context(
                ((lock_dir or root.parent) / f".gpu{gpu}.lock").open("a")
            )
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as e:
                raise LaunchUnavailable(f"Another throughput job owns GPU {gpu}") from e
        try:
            devices = preflight(gpus, ports)
        except (
            RuntimeError,
            OSError,
            ValueError,
            TypeError,
            LookupError,
            subprocess.SubprocessError,
            csv.Error,
        ) as exc:
            raise LaunchUnavailable(str(exc)) from exc
        if before_launch is not None:
            before_launch(devices)
        config = [
            {
                "gpu": gpu,
                "port": port,
                **devices[gpu],
                "args": command(alias, port, limit=limit, judge=judge),
            }
            for gpu, port in zip(gpus, ports, strict=True)
        ]
        (root / "servers.json").write_text(json.dumps(config, indent=2) + "\n")
        previous = {
            sig: signal.signal(sig, interrupted)
            for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM)
        }
        try:
            for spec in config:
                # This vLLM build parses each visible device as an integer.
                cache = Path(
                    stack.enter_context(
                        tempfile.TemporaryDirectory(
                            prefix=f"mmprolong_g{spec['gpu']}_", dir="/tmp"
                        )
                    )
                )
                env = {
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": str(spec["gpu"]),
                    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                    "TRITON_CACHE_DIR": str(cache / "triton"),
                    "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"),
                    "VLLM_CACHE_ROOT": str(cache / "vllm"),
                    "LIBRARY_PATH": "/usr/lib/x86_64-linux-gnu:"
                    + os.getenv("LIBRARY_PATH", ""),
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "MODELSCOPE_OFFLINE": "1",
                    "VLLM_NO_USAGE_STATS": "1",
                    "VLLM_DO_NOT_TRACK": "1",
                    "VLLM_USE_FLASHINFER_SAMPLER": "0",
                    "VLLM_BATCH_INVARIANT": "0",
                    "TOKENIZERS_PARALLELISM": "false",
                    "OMP_NUM_THREADS": "4",
                }
                if judge:
                    env.update(
                        VLLM_WORKER_MULTIPROC_METHOD="spawn",
                        VLLM_USE_V2_MODEL_RUNNER="0",
                    )
                for k in (
                    "VLLM_PORT",
                    "VLLM_HOST_IP",
                    "VLLM_API_KEY",
                    "MASTER_ADDR",
                    "MASTER_PORT",
                    "RANK",
                    "LOCAL_RANK",
                    "WORLD_SIZE",
                    "LOCAL_WORLD_SIZE",
                    "NPROC_PER_NODE",
                    "NNODES",
                    "NODE_RANK",
                    "PROMETHEUS_MULTIPROC_DIR",
                ):
                    env.pop(k, None)
                with (root / f"gpu{spec['gpu']}.log").open("x") as log:
                    child = subprocess.Popen(
                        spec["args"],
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                procs.append(child)
                print(
                    f"GPU {spec['gpu']} port {spec['port']} PID {child.pid}", flush=True
                )
            _wait(procs, ports, alias, 1200)
            yield procs
        finally:
            for sig in previous:
                signal.signal(sig, signal.SIG_IGN)
            try:
                _stop(procs)
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
