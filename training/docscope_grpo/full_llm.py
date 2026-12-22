"""Four FSDP2 trainers, two Swift rollout replicas, external DocScope Judge."""

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import httpx

from agent import launcher
from agent.logging import atomic, read, sha

from . import full_retry, train
from . import hybrid_pair as pair
from .hybrid_reward import MODEL, TEMPLATE, request

SOURCE = pair.LOCAL / "pair_20261215_231108"
DIGEST = "537b4401ebf4ee391bf8da1abb638607955a53f8f6b8ba510d15458fa37b3fd8"


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpus",
        type=int,
        nargs=6,
        required=True,
        help="Four trainer IDs then two rollout IDs",
    )
    parser.add_argument("--judge-url", default="http://127.0.0.1:28765/v1")
    parser.add_argument("--port", type=int, default=18766)
    parser.add_argument("--group-port", type=int, default=51216)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--full-root", type=Path, default=pair.FULL_ROOT)
    parser.add_argument(
        "--cpu-offload", action="store_true", help="Explicit memory fallback for FSDP2"
    )
    parser.add_argument(
        "--safe-rollout",
        action="store_true",
        help="Eager rollout without prefix caching",
    )
    parser.add_argument(
        "--smoke-only", action="store_true", help="Three updates, no model export"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Only prepare plans, no GPUs or network"
    )
    args = parser.parse_args(argv)
    args.judge_url = args.judge_url.rstrip("/")
    if len(set(args.gpus)) != 6 or min(args.gpus) < 0:
        parser.error("Expected six distinct nonnegative GPU IDs")
    url = httpx.URL(args.judge_url)
    if (
        url.scheme not in ("http", "https")
        or not url.host
        or url.path != "/v1"
        or url.query
        or url.userinfo
    ):
        parser.error("Expected Judge base URL ending in /v1 without credentials")
    if (
        args.port == args.group_port
        or not all(1024 <= i <= 65535 for i in [args.port, args.group_port])
        or (
            url.host in ("localhost", "127.0.0.1")
            and url.port in (args.port, args.group_port)
        )
    ):
        parser.error(
            "Choose distinct available ports for Judge, rollout and weight sync"
        )
    return args


def make_plan(args, root, folder, steps):
    config = read(train.HERE / "full_fsdp2.json")
    config["fsdp"] = "full_shard auto_wrap" + (" offload" if args.cpu_offload else "")
    config["fsdp_config"].update(
        cpu_offload=args.cpu_offload, state_dict_type="FULL_STATE_DICT"
    )
    atomic(root / "fsdp.json", config)

    # Inherit the frozen Hybrid objective and the original sync_each_batch setting.
    cmd = pair.train_command(
        "full", root / "fixed.jsonl", folder, steps, 16, smoke=args.smoke_only
    )
    for key, value in {
        "--fsdp": root / "fsdp.json",
        "--freeze_vit": "true",
        "--freeze_aligner": "true",
        "--vllm_mode": "server",
        "--sleep_level": "0",
    }.items():
        cmd[cmd.index(key) + 1] = str(value)
    engine = json.loads(cmd[cmd.index("--vllm_engine_kwargs") + 1])
    mm_limit = cmd[cmd.index("--vllm_limit_mm_per_prompt") + 1]
    for name in (
        "tensor_parallel_size",
        "max_num_seqs",
        "gpu_memory_utilization",
        "max_model_len",
        "enforce_eager",
        "enable_prefix_caching",
        "mm_processor_cache_gb",
        "limit_mm_per_prompt",
        "engine_kwargs",
    ):
        i = cmd.index("--vllm_" + name)
        del cmd[i : i + 2]
    cmd += [
        "--offload_model",
        "false",
        "--offload_optimizer",
        "false",
        "--async_generate",
        "false",
        "--vllm_server_host",
        "127.0.0.1",
        "--vllm_server_port",
        str(args.port),
        "--vllm_server_group_port",
        str(args.group_port),
        "--vllm_server_timeout",
        "1200",
        "--callbacks",
        "docscope_full_llm",
    ]
    if not args.safe_rollout:
        engine["mamba_cache_mode"] = "align"
    rollout = pair.PY + [
        "swift.cli.rollout",
        "--model",
        str(pair.BASE),
        "--model_type",
        "qwen3_5",
        "--torch_dtype",
        "bfloat16",
        "--enable_thinking",
        "false",
        "--seed",
        "42",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--vllm_use_async_engine",
        "false",
        "--vllm_tensor_parallel_size",
        "1",
        "--vllm_data_parallel_size",
        "2",
        "--vllm_max_num_seqs",
        "8",
        "--vllm_gpu_memory_utilization",
        "0.80",
        "--vllm_max_model_len",
        "8192",
        "--vllm_mm_processor_cache_gb",
        "2",
        "--vllm_enforce_eager",
        str(args.safe_rollout).lower(),
        "--vllm_enable_prefix_caching",
        str(not args.safe_rollout).lower(),
        "--vllm_limit_mm_per_prompt",
        mm_limit,
        "--vllm_engine_kwargs",
        json.dumps(engine),
    ]
    return {
        "commands": {"train": cmd, "rollout": rollout},
        "folder": str(folder),
        "steps": steps,
        "devices": {"train": args.gpus[:4], "rollout": args.gpus[4:]},
        "sha256": DIGEST,
        "batch": 16,
        "judge_url": args.judge_url,
    }


def check_judge(client, url):
    deadline = time.monotonic() + 900
    print(f"Waiting up to 15 minutes for Judge at {url}", flush=True)
    while True:
        try:
            models = (
                client.get(url + "/models", timeout=10)
                .raise_for_status()
                .json()["data"]
            )
            break
        except httpx.TransportError as exc:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Check cn7 Judge and SSH tunnel at {url}") from exc
            time.sleep(5)
    if MODEL not in [m["id"] for m in models]:
        raise RuntimeError(f"Expected {MODEL} from {url}, got {models}")
    for answer, expected in (("four", True), ("five", False)):
        prompt = TEMPLATE.format(
            question="What is two plus two?", gold_answer="4", model_answer=answer
        )
        result = request(client, url, prompt, 512)
        if not result["decision"] or result["decision"]["consistent"] is not expected:
            raise RuntimeError(f"Judge preflight failed: {result}")
    print("External Judge verified:", url, flush=True)


def wait_rollout(server, port, *, expected_world_size=2):
    deadline = time.monotonic() + 1800
    with httpx.Client(
        base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=5
    ) as client:
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError("Rollout startup failed. Inspect rollout.log")
            try:
                if client.get("/health/").is_success:
                    world = client.get("/get_world_size/").raise_for_status().json()
                    info = client.post("/get_engine_type/").raise_for_status().json()
                    if (
                        world["world_size"] != expected_world_size
                        or info["enable_lora"]
                        or info["engine_type"] != "LLMEngine"
                    ):
                        raise RuntimeError(
                            f"Unexpected rollout configuration: {world} {info}"
                        )
                    print("Swift rollout ready:", world, info, flush=True)
                    return
            except httpx.TransportError:
                pass
            time.sleep(3)
    raise TimeoutError("Rollout startup exceeded 30 minutes. Inspect rollout.log")


def monitor(trainer, server, root, ids, begin):
    with (root / "resources.jsonl").open("x") as stream:
        while trainer.poll() is None:
            if server.poll() is not None:
                raise RuntimeError("Rollout exited early. Inspect rollout.log")
            try:
                sample = pair.gpu_sample()
                record = {"gpu": {i: sample[i] for i in ids}}
            except (OSError, subprocess.SubprocessError, KeyError, ValueError) as exc:
                record = {"sampling_error": str(exc)}
            record["seconds"] = round(time.monotonic() - begin, 2)
            print(json.dumps(record), file=stream, flush=True)
            try:
                trainer.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
    if trainer.returncode:
        raise RuntimeError(
            f"Trainer exited {trainer.returncode}. Inspect {root}/train.log"
        )


def run(args, root, folder, plan):
    with httpx.Client(trust_env=False, timeout=120) as client:
        check_judge(client, args.judge_url)
    cache = root / "judge_cache"
    (cache / "failures").mkdir(parents=True)
    full_retry.copy_cache(SOURCE, cache)
    os.environ.update(
        AGENT_REQUIRE_IDLE="1",
        AGENT_GPU_WAIT_SECONDS="0",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
    )
    jobs = []
    with ExitStack() as stack:
        for i in sorted(args.gpus):
            handle = stack.enter_context((pair.OUT / f"gpu{i}.lock").open("a"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launcher.check_gpus(args.gpus)
        for port in (args.port, args.group_port):
            if not launcher.port_available(port):
                raise RuntimeError(f"Port {port} in use")
        folder.mkdir(parents=True, exist_ok=False)
        if shutil.disk_usage(folder).free < (3 if args.smoke_only else 60) * train.GIB:
            raise OSError(f"Insufficient space for output in {folder}")
        start = time.monotonic()
        try:
            server = pair.start(
                plan["commands"]["rollout"], args.gpus[4:], root / "rollout.log"
            )
            jobs.append(server)
            wait_rollout(server, args.port)
            launcher.check_gpus(args.gpus[:4])
            begin = time.monotonic()
            trainer = pair.start(
                plan["commands"]["train"],
                args.gpus[:4],
                root / "train.log",
                DOCSCOPE_REPORT=str(folder),
                DOCSCOPE_CACHE=str(cache),
                DOCSCOPE_JUDGE=args.judge_url,
                DOCSCOPE_REMOTE_JUDGE="1",
            )
            jobs.append(trainer)
            monitor(trainer, server, root, args.gpus, begin)
            end = time.monotonic()
        finally:
            with launcher.cleanup_guard():
                launcher.stop_groups(jobs[::-1], signal.SIGTERM, 20)
    steps = plan["steps"]
    expected = [] if args.smoke_only else [folder / f"checkpoint-{steps}"]
    if list(folder.glob("checkpoint-*")) != expected:
        raise RuntimeError(f"Unexpected checkpoint layout in {folder}")
    stats = pair.audit(folder, root, steps, 16, args.smoke_only)
    if not stats["nonzero_gradient_steps"]:
        raise RuntimeError(f"Inspect gradients and reward failures: {stats}")
    if stats["zeroed_groups"]:
        print("Warning: quarantined Judge groups:", stats["zeroed_groups"], flush=True)
    stats.update(
        wall_s=end - begin,
        with_rollout_startup_s=end - start,
        cn5_gpu_hours=6 * (end - start) / 3600,
    )
    atomic(root / "summary.json", stats)
    print("Verified:", root / "summary.json", stats, flush=True)


def main(argv=None):
    args = arguments(argv)
    tag = f"full_llm_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
    root = (args.output_dir or pair.LOCAL / tag).resolve()
    folder = args.full_root.resolve() / root.name / "full_llm"
    root.mkdir(parents=True, exist_ok=False)
    print("Run:", root, "\nModel output:", folder, flush=True)
    print(
        "Train",
        args.gpus[:4],
        "rollout",
        args.gpus[4:],
        "external Judge",
        args.judge_url,
        flush=True,
    )
    atomic(
        root / "judge.json",
        {"url": args.judge_url, "model": MODEL, "prompt": sha(pair.PROMPT)},
    )
    data = full_retry.copy_inputs(SOURCE, root, 16, sharded=False)
    if data["sha256"] != DIGEST or data["rows"] != 376:
        raise ValueError("Frozen training plan changed")
    steps = 3 if args.smoke_only else data["rows"] // 4
    plan = make_plan(args, root, folder, steps)
    atomic(root / "plan.json", plan)
    if args.dry_run:
        print("Prepared plan only:", root / "plan.json")
        return
    if shutil.disk_usage(root).free < 3 * train.GIB:
        raise OSError("Insufficient local space for logs and caches")
    detached = signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    with launcher.interrupt_handler():
        if detached:
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        run(args, root, folder, plan)


if __name__ == "__main__":
    main()
