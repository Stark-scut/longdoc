"""Launch a shared, frozen DocScope judge and two isolated GRPO jobs on cn5."""

import argparse
import fcntl
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import httpx
import psutil

from agent import launcher
from agent.logging import atomic, read, sha
from training.reasoner_rl.docscope import lines

from . import full_retry, train
from .gpu_monitor import gpu_sample
from .dev_judge import PROMPT, SCHEMA, parse
from .hybrid_data import BASE, DEFAULT_OUT, JUDGE, prepare
from .hybrid_reward import MODEL, request
from .prepare import OUT, R

LOCAL = R / "output/docscope_grpo_hybrid"
FULL_ROOT = Path("/media/data4/leizh/docscope_grpo_hybrid")
DEVICES = {"lora": [0, 1], "full": [2, 3, 4, 5], "judge": [6]}
PY = [sys.executable, "-B", "-u", "-m"]


def environment(ids):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=",".join(map(str, ids)),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        PYTHONPATH=str(R) + os.pathsep + os.getenv("PYTHONPATH", ""),
        OMP_NUM_THREADS="4",
        IMAGE_MIN_TOKEN_NUM="4",
        IMAGE_MAX_TOKEN_NUM="1024",
        HF_HUB_OFFLINE="1",
        MODELSCOPE_CACHE=str(OUT / "cache"),
        HF_DATASETS_CACHE=str(OUT / "cache/hf"),
        TOKENIZERS_PARALLELISM="false",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_USE_FLASHINFER_SAMPLER="0",
        VLLM_USE_V2_MODEL_RUNNER="0",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        NCCL_IB_DISABLE="1",
        NCCL_NET="Socket",
    )
    for key in (
        "MASTER_ADDR",
        "MASTER_PORT",
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
        "NPROC_PER_NODE",
    ):
        env.pop(key, None)
    return env


def judge_command(port):
    return PY + [
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(BASE),
        "--served-model-name",
        MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        "48",
        "--max-num-batched-tokens",
        "4096",
        "--gpu-memory-utilization",
        "0.80",
        "--limit-mm-per-prompt",
        '{"image":0,"video":0}',
        "--enforce-eager",
        "--seed",
        "42",
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
        "--mamba-cache-mode",
        "align",
        "--chat-template-content-format",
        "string",
        "--default-chat-template-kwargs",
        '{"enable_thinking":false}',
    ]


def train_command(mode, dataset, folder, steps, batch, smoke=False):
    ranks = len(DEVICES[mode])
    flags = train.arguments(mode, steps, folder, fixed_data=dataset)
    for key, value in {
        "--external_plugins": train.HERE / "docscope_hybrid_plugin.py",
        "--reward_funcs": "docscope_hybrid",
        "--gradient_accumulation_steps": batch // ranks,
        "--vllm_max_num_seqs": batch // ranks,
        "--save_strategy": "no" if smoke else "steps",
    }.items():
        flags[flags.index(key) + 1] = str(value)
    flags += ["--generation_batch_size", str(batch)]
    if mode == "full":
        # FSDP2 CPU offload cannot afford a replicated FP32 gradient buffer on A6000.
        flags += [
            "--accelerator_config",
            json.dumps(
                {"dispatch_batches": False, "gradient_accumulation_kwargs": {"sync_each_batch": True}}
            ),
        ]
    return PY + [
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={ranks}",
        "--module",
        "swift.cli.rlhf",
        *flags,
    ]


def seed_cache(cache):
    manifest = read(JUDGE / "manifest.json")
    if (
        manifest["model"] != str(BASE)
        or manifest["prompt_sha"] != sha(PROMPT)
        or manifest["schema"] != SCHEMA
        or manifest["thinking"]
        or manifest["temperature"] != 0
        or manifest["seed"] != 42
        or manifest["input_sha"] != sha(DEFAULT_OUT / "generations.jsonl")
    ):
        print("Skipping incompatible offline cache")
        return
    count = 0
    for file in (JUDGE / "judgments").glob("*.json"):
        rec = read(file)
        if (
            rec["key"] == file.stem
            and rec["finish_reason"] == "stop"
            and rec["decision"]
            and parse(rec["raw"]) == rec["decision"]
        ):
            shutil.copyfile(file, cache / file.name)
            count += 1
    print(f"Seeded {count} frozen offline judgments. Only identical question and answer prompts can hit.")


def start(cmd, ids, logfile, **kwargs):
    env = environment(ids)
    env.update(kwargs)
    with logfile.open("x") as log:
        proc = subprocess.Popen(
            cmd, env=env, cwd=R, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    print(f"GPU {ids}, PID {proc.pid}, log {logfile}", flush=True)
    return proc


def readiness(judge, port, url):
    launcher.wait_ready([judge], [port], {"roles": {"locator": {"model": MODEL}}}, 1200)
    with httpx.Client(trust_env=False, timeout=120) as client:
        prompt = PROMPT.read_text().format(
            question="What is two plus two?", gold_answer="4", model_answer="four"
        )
        result = request(client, url, prompt, 512)
        if not result["decision"] or not result["decision"]["consistent"]:
            raise RuntimeError(f"Judge preflight failed: {result}")
    print("Judge ready. Structured-output probe passed.")


def audit(folder, root, steps, batch, smoke):
    expected = [r["qid"] for r in lines(root / "fixed.audit.jsonl")][: steps * batch // 4]
    logs = list(lines(folder / "rewards.jsonl"))
    if len(logs) != steps:
        raise ValueError(f"{len(logs)} reward batches, expected {steps}")
    routes = Counter()
    mixed = quarantined = 0
    order = []
    for event in logs:
        rows = event["rows"]
        if len(rows) != batch:
            raise ValueError("Incomplete reward batch")
        for i in range(0, batch, 4):
            group = rows[i : i + 4]
            ids = {r["qid"] for r in group}
            if len(ids) != 1:
                raise ValueError("Mixed question IDs in a GRPO group")
            qid = next(iter(ids))
            order.append(qid)
            routes.update(r["route"] for r in group)
            if qid in event["quarantined"]:
                quarantined += 1
            else:
                mixed += len({r["score"] for r in group}) > 1
    if order != expected:
        raise ValueError("Rollout order did not match the fixed input plan")
    metrics = [r for r in lines(folder / "logging.jsonl") if "grad_norm" in r]
    grads = [float(r["grad_norm"]) for r in metrics]
    if not grads or not all(map(math.isfinite, grads)):
        raise ValueError("Missing or non-finite gradient")
    if not smoke:
        train.verify(folder, folder.name, steps)
    return {
        "steps": steps,
        "groups": len(order),
        "mixed_groups": mixed,
        "zeroed_groups": quarantined,
        "nonzero_gradient_steps": sum(g > 0 for g in grads),
        "routes": routes,
        "reward_wall_s": sum(r["seconds"] for r in logs),
        "matched_schedule": True,
        "checkpoint": None if smoke else str(folder / f"checkpoint-{steps}"),
    }


def utilization(local, mode, seconds, devices=DEVICES):
    """Keep the shared judge out of per-trainer GPU-hour totals."""
    ids = devices[mode]
    readings = [
        r["gpu"][str(i)] for r in lines(local / "resources.jsonl") if r["seconds"] <= seconds for i in ids
    ]
    return {
        "gpu_hours": seconds * len(ids) / 3600,
        "peak_mib": max((x[0] for x in readings), default=None),
        "mean_utilization": sum(x[1] for x in readings) / len(readings) if readings else None,
    }


def run_pair(
    root, full_root, judge, url, batch, smoke, data, *, devices=DEVICES, interval=20, checkpoint=None
):
    local = root / f"{'smoke' if smoke else 'train'}_b{batch}"
    local.mkdir()
    folders = {"lora": local / "lora", "full": full_root / local.name / "full"}
    if "lora" not in devices:
        del folders["lora"]
    steps = 2 if smoke else data["rows"] * 4 // batch
    if data["rows"] * 4 % batch:
        raise ValueError("Incomplete final rollout batch")
    cmds = {m: train_command(m, root / "fixed.jsonl", f, steps, batch, smoke) for m, f in folders.items()}
    if "lora" not in devices and not smoke:
        cmds["full"] = full_retry.configure(cmds["full"], root, interval, checkpoint)
    print(f"{local.name}: {steps} updates, {batch // 4} questions per batch, G=4")
    atomic(
        local / "plan.json",
        {
            "commands": cmds,
            "folders": {k: str(f) for k, f in folders.items()},
            "devices": devices,
            "steps": steps,
            "batch": batch,
            "sha256": data["sha256"],
        },
    )
    if sha(root / "fixed.jsonl") != data["sha256"]:
        raise ValueError("Training inputs changed")
    jobs, reports = {}, {}
    start_time = time.monotonic()
    launcher.check_gpus([gpu for m in folders for gpu in devices[m]])
    try:
        for mode, folder in folders.items():
            folder.mkdir(parents=True)
            if checkpoint and not smoke and mode == "full":
                full_retry.copy_prefix(checkpoint, folder)
            jobs[mode] = start(
                cmds[mode],
                devices[mode],
                local / f"{mode}.log",
                DOCSCOPE_REPORT=str(folder),
                DOCSCOPE_CACHE=str(root / "judge_cache"),
                DOCSCOPE_JUDGE=url,
            )
        with (local / "resources.jsonl").open("x") as stream:
            last = None
            while len(reports) < len(jobs):
                if judge.poll() is not None:
                    raise RuntimeError("Shared judge exited. Inspect judge.log.")
                for mode, proc in jobs.items():
                    if mode in reports or proc.poll() is None:
                        continue
                    code = proc.returncode
                    reports[mode] = {"exit_code": code, "wall_s": time.monotonic() - start_time}
                    print(mode, "exit", code, flush=True)
                    if code and smoke:
                        return False
                try:
                    gpu = gpu_sample()
                    print(
                        json.dumps(
                            {
                                "seconds": round(time.monotonic() - start_time, 2),
                                "gpu": {i: gpu[i] for ids in devices.values() for i in ids},
                            }
                        ),
                        file=stream,
                        flush=True,
                    )
                except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                    print("GPU monitor:", exc)
                counts = []
                for folder in folders.values():
                    file = folder / "rewards.jsonl"
                    counts.append(len(file.read_bytes().splitlines()) if file.exists() else 0)
                if last != counts:
                    progress = ", ".join(f"{m} {n}/{steps}" for m, n in zip(folders, counts))
                    print("Reward batches:", progress, flush=True)
                    last = counts
                if len(reports) < len(jobs):
                    time.sleep(10)
    finally:
        with launcher.cleanup_guard():
            launcher.stop_groups(list(jobs.values()), signal.SIGTERM, 20)
    for mode, folder in folders.items():
        reports[mode].update(utilization(local, mode, reports[mode]["wall_s"], devices))
        if not reports[mode]["exit_code"]:
            try:
                reports[mode].update(audit(folder, root, steps, batch, smoke))
                if checkpoint and not smoke:
                    reports[mode]["resumed_from"] = str(checkpoint)
                elif reports[mode]["gpu_hours"]:
                    reports[mode]["mixed_groups_per_gpu_hour"] = (
                        reports[mode]["mixed_groups"] / reports[mode]["gpu_hours"]
                    )
            except (KeyError, TypeError, OSError, ValueError, RuntimeError) as exc:
                reports[mode]["audit_error"] = repr(exc)
        print(mode, reports[mode], flush=True)
    atomic(local / "summary.json", reports)
    return all(r.get("matched_schedule") for r in reports.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--full-root", type=Path, default=FULL_ROOT)
    p.add_argument("--port", type=int, default=18765)
    p.add_argument("--generation-batch-size", type=int, choices=[4, 8, 16], default=16)
    p.add_argument("--full-only-from", type=Path, help="Replay one frozen run with only Full and the judge")
    p.add_argument("--full-gpus", type=int, nargs=4)
    p.add_argument("--judge-gpu", type=int)
    p.add_argument("--save-every", type=int, help="Full-only intermediate checkpoint interval (default 20)")
    p.add_argument(
        "--resume", action="store_true", help="Require a valid sharded checkpoint in --full-only-from"
    )
    p.add_argument("--dry-run", action="store_true", help="Prepare and validate local data and plans only")
    p.add_argument("--smoke-only", action="store_true", help="Two updates per model, no checkpoint")
    p.add_argument(
        "--preflight", action="store_true", help="Pilot on both trainers, then restart clean for training"
    )
    args = p.parse_args()
    source = args.full_only_from.resolve() if args.full_only_from else None
    devices = DEVICES
    if source:
        devices = {
            "full": args.full_gpus or DEVICES["full"],
            "judge": [args.judge_gpu] if args.judge_gpu is not None else DEVICES["judge"],
        }
        if args.save_every is not None and args.save_every < 1:
            p.error("--save-every must be positive")
    elif args.full_gpus or args.judge_gpu is not None or args.resume or args.save_every is not None:
        p.error("GPU overrides, --resume and --save-every require --full-only-from")
    ids = [i for group in devices.values() for i in group]
    if len(set(ids)) != len(ids) or min(ids) < 0:
        p.error("Use distinct nonnegative GPU indices")
    if not 1024 <= args.port <= 65535:
        p.error("Invalid port")
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", AGENT_REQUIRE_IDLE="1")
    os.environ.setdefault("AGENT_GPU_WAIT_SECONDS", "90")
    name = f"{'full' if source else 'pair'}_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
    root = (args.output_dir or LOCAL / name).resolve()
    root.mkdir(parents=True, exist_ok=True)
    full_root = args.full_root.resolve() / root.name
    print("Local run:", root, "\nFull output:", full_root, flush=True)
    detached = signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    with ExitStack() as stack, launcher.interrupt_handler():
        if detached:
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        if not args.dry_run:
            OUT.mkdir(parents=True, exist_ok=True)
        for key in [root / ".lock"] + ([] if args.dry_run else [OUT / f"gpu{i}.lock" for i in ids]):
            handle = stack.enter_context(key.open("a"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "data.json").exists():
            raise FileExistsError("Use a new run directory to preserve previous results")
        (root / "launcher.pid").write_text(f"{os.getpid()}\n")
        batch = args.generation_batch_size
        checkpoint = full_retry.latest_checkpoint(source, batch) if args.resume else None
        data = full_retry.copy_inputs(source, root, batch) if source else prepare(root)
        interval = args.save_every or 20
        if source:
            print("Full starting from", checkpoint or BASE, "on GPUs", devices, flush=True)
            if interval >= data["rows"] * 4 // batch:
                p.error("Choose --save-every smaller than the number of training steps")
        cmd = judge_command(args.port)
        if args.dry_run:
            steps = data["rows"] * 4 // batch
            plans = {
                m: train_command(m, root / "fixed.jsonl", folder / f"train_b{batch}" / m, steps, batch)
                for m, folder in (("lora", root), ("full", full_root))
                if m in devices
            }
            if source:
                plans["full"] = full_retry.configure(plans["full"], root, interval, checkpoint)
            atomic(root / "dry_plan.json", {"train": plans, "judge": cmd, "devices": devices, "steps": steps})
            print(f"Dry run: {steps} steps, {data['rows'] * 4} completions per model. No GPU jobs started.")
            return
        launcher.check_gpus(ids)
        if not launcher.port_available(args.port):
            raise RuntimeError(f"Port {args.port} busy; choose another --port")
        full_root.mkdir(parents=True)
        # Up to three sharded FP32 model + Adam states coexist during checkpoint rotation.
        free_gib = 350 if source and not args.smoke_only else 60
        if (
            shutil.disk_usage(full_root).free < free_gib * train.GIB
            or shutil.disk_usage(root).free < 5 * train.GIB
        ):
            raise OSError("Insufficient space for Full checkpoint or local logs")
        print("Host available GiB:", round(psutil.virtual_memory().available / train.GIB, 1))
        cache = root / "judge_cache"
        cache.mkdir()
        if source:
            full_retry.copy_cache(source, cache)
        else:
            seed_cache(cache)
        url = f"http://127.0.0.1:{args.port}/v1"
        atomic(root / "judge.json", {"command": cmd, "prompt": sha(PROMPT), "full_root": str(full_root)})
        judge = start(cmd, devices["judge"], root / "judge.log")
        try:
            readiness(judge, args.port, url)
            if args.smoke_only or args.preflight:
                while not run_pair(root, full_root, judge, url, batch, True, data, devices=devices):
                    logs = "\n".join(
                        p.read_text(errors="replace") for p in (root / f"smoke_b{batch}").glob("*.log")
                    )
                    if (
                        source
                        or batch == 4
                        or not any(
                            k in logs.lower()
                            for k in ("out of memory", "outofmemoryerror", "cuda error: memory allocation")
                        )
                    ):
                        raise RuntimeError("Smoke failed. Inspect smoke_b*/{lora,full}.log")
                    batch //= 2
                    print(f"Smoke OOM, retrying both with generation batch {batch}", flush=True)
                if args.smoke_only:
                    return
            if not run_pair(
                root,
                full_root,
                judge,
                url,
                batch,
                False,
                data,
                devices=devices,
                interval=interval,
                checkpoint=checkpoint,
            ):
                raise RuntimeError("Incomplete run. Inspect train_b*/summary.json and trainer logs.")
            print("Finished:", root / f"train_b{batch}/summary.json")
        finally:
            with launcher.cleanup_guard():
                launcher.stop_groups([judge], signal.SIGTERM, 20)


if __name__ == "__main__":
    main()
