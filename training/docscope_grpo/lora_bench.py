"""LoRA diagnostics or ZeRO-2 training with two trainers and one or two rollout GPUs."""

import argparse
import fcntl
import json
import math
import os
import shutil
import signal
import statistics
import subprocess
import time
import traceback
from contextlib import ExitStack
from datetime import datetime
from importlib import metadata
from pathlib import Path

from safetensors import SafetensorError

from agent import launcher
from agent.logging import atomic, read, sha
from training.reasoner_rl.docscope import jsonl, lines

from . import hybrid_pair as pair
from . import train
from .docscope_pages import ROOT
from .full_llm import wait_rollout
from .gpu_monitor import gpu_sample
from .lora_checks import check_step, performance
from .lora_metrics import CompletionTracker, verify_adapters

# training world size, global completion batch. Remaining GPUs serve rollout.
CONFIG = {"L0": (4, 4), "L1": (4, 16), "L2": (2, 16)}
SYNC_CASES = ("D2", "D1", "D0")
SYNC_STEPS = 5
STEPS = 20
TRAIN_STEPS = 296
CHECKPOINTS = (74, 148, 222, 296)
DATA = ROOT / "bm25"


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--gpus",
        type=int,
        nargs="+",
        help="Four IDs, or three for --train-zero2. First two train with ZeRO-2.",
    )
    group.add_argument(
        "--auto", action="store_true", help="Choose four idle A6000s on cn5 at launch"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--train-zero2",
        action="store_true",
        help="Train LLM LoRA on the complete BM25 data with D2",
    )
    mode.add_argument(
        "--sync-test",
        action="store_true",
        help="Use run_lora_bench.sh to select the DeepSpeed venv",
    )
    p.add_argument(
        "--cases",
        nargs="+",
        choices=[*CONFIG, *SYNC_CASES],
        help="Diagnostics only. Default L0 L1 L2, or D2 with --sync-test.",
    )
    p.add_argument("--output-dir", type=Path)
    p.add_argument(
        "--hybrid-v2",
        action="store_true",
        help="Use structured DocScope and frozen cn7 judge",
    )
    p.add_argument("--port", type=int)
    p.add_argument("--group-port", type=int)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Explicit GPU IDs only. No GPU or server calls.",
    )
    a = p.parse_args(argv)
    if a.hybrid_v2 and not a.train_zero2:
        p.error("--hybrid-v2 requires --train-zero2")
    if a.train_zero2 and a.cases:
        p.error("--train-zero2 always runs D2. Omit --cases.")
    a.auto_port = a.train_zero2 and a.port is None and a.group_port is None
    if a.port is None:
        a.port = 18796 if a.train_zero2 else 18786
    if a.group_port is None:
        a.group_port = 51246 if a.train_zero2 else 51236
    allowed = SYNC_CASES if a.sync_test or a.train_zero2 else CONFIG
    a.cases = a.cases or (["D2"] if a.sync_test or a.train_zero2 else list(CONFIG))
    if not set(a.cases) <= set(allowed):
        p.error("D0/D1/D2 require --sync-test and cannot be mixed with L0/L1/L2")
    if a.dry_run and a.auto:
        p.error("Provide explicit GPU IDs for a dry run")
    if a.gpus:
        if len(a.gpus) not in ((3, 4) if a.train_zero2 else (4,)):
            p.error("Expected four GPUs, or three for --train-zero2")
        if min(a.gpus) < 0 or len(set(a.gpus)) != len(a.gpus):
            p.error("Provide distinct nonnegative GPU IDs")
    if len(set(a.cases)) != len(a.cases):
        p.error("Duplicate cases")
    if a.port == a.group_port or not all(
        1024 <= i <= 65535 for i in (a.port, a.group_port)
    ):
        p.error("Specify two different ports in 1024..65535")
    return a


def prepare(root, *, train_zero2=False):
    manifest = read(DATA / "manifest.json")
    check = read(DATA / "swift_check.json")
    if (
        manifest["reward"] != "docscope_quantity_v2"
        or manifest["retriever"] != "bm25"
        or manifest["prompt_sha"] != sha(train.V5C_PROMPT)
        or check["total"] != 1183
        or check["max_tokens"] > 8192
        or manifest["max_images"] > train.MAX_IMAGES
        or not sha(DATA / "train.jsonl") == manifest["sha"] == check["sha"]
        or sha(DATA / "train.audit.jsonl") != manifest["audit_sha"]
    ):
        raise ValueError("BM25 inputs differ from verified data")
    dataset = list(lines(DATA / "train.jsonl"))
    meta = list(lines(DATA / "train.audit.jsonl"))
    if len(dataset) != len(meta) or len(dataset) != 1183:
        raise ValueError("Unexpected dataset size")
    order = list(range(len(dataset)))
    if train_zero2:
        # TRL RepeatSampler drops incomplete groups of four prompts. Keep every
        # original row in order, then repeat just the first input at the end.
        selected = [*order, 0]
        if len(selected) != TRAIN_STEPS * 4 or len({m["qid"] for m in meta}) != 598:
            raise ValueError("Unexpected training schedule")
        for file in {image for row in dataset for image in row["images"]}:
            if not Path(file).is_file():
                raise FileNotFoundError(file)
    else:
        # Shared benchmark-only prefix. Exercise both memory extremes even in L0.
        for slot, key in [(4, "est_tokens"), (12, "n_images")]:
            best = max(
                range(len(meta)), key=lambda i: (meta[i][key], meta[i]["est_tokens"])
            )
            if best in order[:4]:
                continue
            j = order.index(best)
            order[slot], order[j] = order[j], order[slot]
        selected = order[: STEPS * 4]
    rows = []
    for i, idx in enumerate(selected):
        row = dataset[idx]
        # Opaque audit index in the existing non-model reward field only.
        ref = json.loads(row["solution"])
        rows.append(
            {**row, "solution": json.dumps({**ref, "bench_row": i}, ensure_ascii=False)}
        )
    jsonl(root / "fixed.jsonl", rows)
    jsonl(
        root / "fixed.audit.jsonl",
        (
            {
                "bench_row": i,
                "source_line": idx + 1,
                **meta[idx],
                **({"padding": i >= len(dataset)} if train_zero2 else {}),
            }
            for i, idx in enumerate(selected)
        ),
    )
    return {
        "source_sha": manifest["sha"],
        "fixed_sha": sha(root / "fixed.jsonl"),
        "reward_sha": sha(train.HERE / "quantity_reward.py"),
        "protocol_sha": sha(train.HERE / "reward.py"),
        "audit_sha": sha(root / "fixed.audit.jsonl"),
        "prompt_sha": manifest["prompt_sha"],
        **(
            {
                "unique_questions": 598,
                "original_rows": len(dataset),
                "training_rows": len(rows),
                "padding_source_line": 1,
            }
            if train_zero2
            else {}
        ),
    }


def plan(case, root, a):
    if a.train_zero2 and case != "D2":
        raise ValueError("Production training requires ZeRO-2")
    sync = case in SYNC_CASES
    ranks, batch = CONFIG["L2" if sync else case]
    steps = SYNC_STEPS if sync else STEPS
    checkpoints = CHECKPOINTS
    if a.hybrid_v2:
        from .structured_training import SAVE_AT, configure_reward

        checkpoints = SAVE_AT
    if a.train_zero2:
        steps = checkpoints[-1]
    folder = root / case / "trainer"
    flags = train.arguments(
        "lora", steps, folder, fixed_data=root / "fixed.jsonl", quantity_bm25=True
    )

    def change(name, value):
        flags[flags.index("--" + name) + 1] = str(value)

    change("gradient_accumulation_steps", batch // ranks)
    if a.train_zero2:
        change("save_steps", checkpoints[0])
        flags += ["--save_total_limit", str(len(checkpoints))]
        if a.hybrid_v2:
            configure_reward(flags, True)
    else:
        change("save_strategy", "no")
    change("vllm_max_num_seqs", batch // ranks)
    flags.insert(
        flags.index("--reward_funcs"), str(train.HERE / "docscope_lora_probe.py")
    )
    flags += [
        "--callbacks",
        "docscope_lora_probe",
        "--generation_batch_size",
        str(batch),
        "--async_generate",
        "false",
        "--freeze_llm",
        "false",
    ]
    cmds = {}
    if sync:
        change("callbacks", "docscope_sync_probe")
        change("gradient_checkpointing", "false" if case == "D1" else "true")
        if case == "D2":
            # Swift chooses a different default under DeepSpeed. Match the original L2.
            flags += [
                "--deepspeed",
                "zero2",
                "--gradient_checkpointing_kwargs",
                '{"use_reentrant":false}',
            ]
    if case == "L2" or sync:
        replicas = len(a.gpus) - ranks
        change("vllm_mode", "server")
        change("offload_model", "false")
        change("offload_optimizer", "false")
        change("sleep_level", "0")
        change("vllm_max_num_seqs", batch // replicas)
        change("vllm_gpu_memory_utilization", "0.80")
        server = pair.PY + [
            "swift.cli.rollout",
            "--host",
            "127.0.0.1",
            "--port",
            str(a.port),
            "--vllm_data_parallel_size",
            str(replicas),
            "--vllm_use_async_engine",
            "false",
        ]
        for flag in [
            "--model",
            "--model_type",
            "--torch_dtype",
            "--enable_thinking",
            "--seed",
        ]:
            server += [flag, flags[flags.index(flag) + 1]]
        for flag in [
            f
            for f in flags
            if f.startswith("--vllm_")
            and f not in ("--vllm_mode", "--vllm_enable_lora")
        ]:
            i = flags.index(flag)
            server += flags[i : i + 2]
            del flags[i : i + 2]
        cmds["rollout"] = server + ["--vllm_enable_lora", "false"]
        flags += [
            "--vllm_server_host",
            "127.0.0.1",
            "--vllm_server_port",
            str(a.port),
            "--vllm_server_group_port",
            str(a.group_port),
            "--vllm_server_timeout",
            "1200",
        ]
    cmds["train"] = pair.PY + [
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={ranks}",
        "--module",
        "swift.cli.rlhf",
        *flags,
    ]
    return {
        "case": case,
        "train": a.gpus[:ranks],
        "rollout": a.gpus[ranks:],
        "commands": cmds,
        "batch": batch,
        "steps": steps,
        "groups": steps * batch // 4,
        "checkpoints": list(checkpoints) if a.train_zero2 else [],
    }


def select_ports(a):
    if not a.auto_port:
        return
    # Consecutive runs can briefly leave a previous port unavailable.
    for offset in range(64):
        port, group = a.port + offset, a.group_port + offset
        if launcher.port_available(port) and launcher.port_available(group):
            a.port, a.group_port = port, group
            print(f"Rollout ports {port}, {group}", flush=True)
            return
    raise RuntimeError("No free rollout port pair, specify --port and --group-port")


def reserve(stack, a):
    os.environ.update(
        AGENT_REQUIRE_IDLE="1",
        AGENT_GPU_WAIT_SECONDS="0",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
    )
    if a.auto:
        report = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
            text=True,
            capture_output=True,
            check=False,
            timeout=30,
        )
        if report.returncode:
            raise RuntimeError("Cannot query GPUs: " + report.stdout + report.stderr)
        candidates = [
            int(x.split(",")[0]) for x in report.stdout.splitlines() if "A6000" in x
        ]
    else:
        candidates = a.gpus
    required = 4 if a.auto else len(candidates)
    selected = []
    pair.OUT.mkdir(exist_ok=True, parents=True)
    for gpu in candidates:
        handle = stack.enter_context((pair.OUT / f"gpu{gpu}.lock").open("a"))
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            launcher.check_gpus([gpu])
        except (BlockingIOError, launcher.GPUOccupied) as exc:
            handle.close()
            if not a.auto:
                raise
            print(f"Skip GPU {gpu}: {exc}", flush=True)
            continue
        selected.append(gpu)
        if len(selected) == required:
            break
    if len(selected) < required:
        raise RuntimeError(
            f"Found fewer than {required} idle A6000s: {selected}. No jobs launched."
        )
    a.gpus = selected


def monitor(path, jobs, gpus, steps, tracker=None):
    trainer = jobs[-1]
    probe = path / "trainer/probe.jsonl"
    last = time.monotonic()
    done = 0
    with (path / "resources.jsonl").open("x") as out:
        while trainer.poll() is None:
            if any(s.poll() is not None for s in jobs[:-1]):
                raise RuntimeError("Rollout server exited early, see rollout.log")
            if tracker is not None:
                try:
                    tracker.poll()
                except (OSError, KeyError, TypeError, ValueError) as exc:
                    # Keep training if the diagnostic reader fails. Recover from
                    # Swift's raw files during the independent end-of-run audit.
                    print(f"Live completion metrics paused: {exc}", flush=True)
                    tracker = None
            if probe.exists():
                with probe.open() as f:
                    count = sum(line.endswith("\n") for line in f)
                if count > done:
                    done = count
                    last = time.monotonic()
                    print(f"{path.name}: {done}/{steps} steps", flush=True)
            if time.monotonic() - last > 1800:
                raise TimeoutError("No completed step in 30 minutes")
            try:
                point = {"gpu": gpu_sample(gpus)}
            except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
                point = {"error": str(exc)}
            print(json.dumps({"time": time.time(), **point}), file=out, flush=True)
            try:
                trainer.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
    if trainer.returncode:
        raise RuntimeError(
            f"Trainer exit {trainer.returncode}. See {path}/train.log and trainer/probe.jsonl"
        )


def summarize(path, p, elapsed):
    folder = path / "trainer"
    batch = p["batch"]
    events = list(lines(folder / "probe.jsonl"))
    logs = [r for r in lines(folder / "logging.jsonl") if "grad_norm" in r]
    steps = p["steps"]
    if len(logs) != steps or [e["step"] for e in events] != list(range(1, steps + 1)):
        raise ValueError("Missing steps or logs")
    if not p["checkpoints"] and any(folder.glob("checkpoint-*")):
        raise ValueError("Unexpected training checkpoint")
    mixed = changed = other = nonzero = 0
    previous = None
    for event, log in zip(events, logs, strict=True):
        mixed += check_step(event, batch, len(p["train"]))
        first = event["ranks"][0]
        if previous and previous != first["before"]:
            raise ValueError("Discontinuous LoRA adapter snapshots")
        previous = first["after"]
        changed += first["before"] != first["after"]
        active = [any(r["advantages"]) for r in event["ranks"]]
        other += not active[0] and any(active[1:])
        nonzero += first["grad_norm"] > 0
        if not all(
            math.isfinite(float(log[k]))
            for k in ("loss", "reward", "grad_norm", "completions/mean_length")
        ):
            raise ValueError("Nonfinite logging value")
    if not changed or not nonzero or not mixed:
        raise ValueError("No verified adapter update or no reward signal")
    # Common comparison window = rows 5-20, even though step sizes differ.
    size = batch // 4
    gpu_count = len(p["train"]) + len(p["rollout"])
    metrics = performance(events[2:], logs, batch, gpu_count=gpu_count)
    common = performance(
        events[4 // size : 20 // size], logs, batch, gpu_count=gpu_count
    )
    samples = list(lines(path / "resources.jsonl"))
    devices = {}
    for gpu in p["train"] + p["rollout"]:
        vals = [
            (s["time"], s["gpu"][str(gpu)])
            for s in samples
            if str(gpu) in s.get("gpu", {})
        ]
        util = [v[1] for ts, v in vals if events[1]["end"] < ts <= events[-1]["end"]]
        devices[gpu] = {
            "mean_util_pct": statistics.mean(util) if util else None,
            "samples": len(util),
            "peak_mib": max((v[0] for _, v in vals), default=None),
        }
    diagnostics = {}
    if p["case"] in SYNC_CASES:
        backend = "zero2" if p["case"] == "D2" else "ddp"
        ranks = [r for event in events for r in event["ranks"]]
        if any(
            r["backend"] != backend or r["gc"] != (p["case"] != "D1") for r in ranks
        ):
            raise ValueError(
                "Unexpected distributed backend or gradient checkpointing state"
            )
        if not any(r["reference_norm"] > 0 for r in ranks):
            raise ValueError("No gradient signal in sampled LoRA matrices")
        diagnostics = {
            "backend": backend,
            "gradient_checkpointing": ranks[0]["gc"],
            "max_sampled_relative_error": max(r["relative_error"] for r in ranks),
            "single_active_rank_steps": sum(
                sum(any(r["advantages"]) for r in e["ranks"]) == 1 for e in events
            ),
        }
    if p["checkpoints"]:
        diagnostics["adapters"] = verify_adapters(folder, p["checkpoints"])
        diagnostics["quality"] = CompletionTracker(path).finish(
            events, logs, p["checkpoints"]
        )
    return {
        "case": p["case"],
        "status": "ok",
        "steps": steps,
        "mixed_groups": mixed,
        "groups": p["groups"],
        "changed_steps": changed,
        "nonzero_steps": nonzero,
        "other_rank_signal_steps": other,
        "other_rank_test": "observed" if other else "not observed",
        "probe": (
            "reconstructed gradient samples and all adapter weights"
            if p["case"] == "D2"
            else "identical gradients and adapters"
        ),
        **diagnostics,
        "gpu": devices,
        "gpu_sampling_errors": sum("error" in s for s in samples),
        "with_startup_s": elapsed,
        "gpu_hours": elapsed * gpu_count / 3600,
        "warmup_steps": 2,
        "steady": metrics,
        "shared_rows_5_to_20": common,
    }


def execute(root, p, a):
    path = root / p["case"]
    path.mkdir()
    (path / "trainer").mkdir()
    cmds = p["commands"]
    jobs = []
    reward_env = {}
    if a.hybrid_v2:
        from .structured_training import reward_environment

        reward_env = reward_environment(path)
    os.environ["AGENT_GPU_WAIT_SECONDS"] = "45"
    launcher.check_gpus(a.gpus)
    begin = time.monotonic()
    try:
        if p["rollout"]:
            for port in [a.port, a.group_port]:
                if not launcher.port_available(port):
                    raise RuntimeError(f"Port {port} in use")
            jobs.append(pair.start(cmds["rollout"], p["rollout"], path / "rollout.log"))
            wait_rollout(jobs[0], a.port, expected_world_size=len(p["rollout"]))
            launcher.check_gpus(p["train"])
        jobs.append(
            pair.start(cmds["train"], p["train"], path / "train.log", **reward_env)
        )
        tracker = CompletionTracker(path) if p["checkpoints"] else None
        monitor(path, jobs, a.gpus, p["steps"], tracker)
    finally:
        with launcher.cleanup_guard():
            launcher.stop_groups(jobs[::-1], signal.SIGTERM, 20)
    return summarize(path, p, time.monotonic() - begin)


def main(argv=None):
    a = options(argv)
    if (a.train_zero2 or a.sync_test) and metadata.version("deepspeed") != "0.19.9":
        raise RuntimeError("Use run_lora_bench.sh with DeepSpeed 0.19.9")
    label = "lora_zero2" if a.train_zero2 else "lora_bench"
    tag = f"{label}_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
    if a.hybrid_v2:
        from .structured_answers import OUT
        from .structured_training import prepare as prepare_v2
    root = (a.output_dir or (OUT if a.hybrid_v2 else ROOT) / tag).resolve()
    root.mkdir(exist_ok=False, parents=True)
    print("Run directory:", root, flush=True)
    if a.hybrid_v2:
        source = prepare_v2(root, True)
        print("Hybrid v2 ZeRO-2 with", source["steps"], "steps", flush=True)
    else:
        source = prepare(root, train_zero2=a.train_zero2)
    if a.train_zero2 and not a.hybrid_v2:
        print(
            "ZeRO-2, 1183 inputs + 1 repeat, 296 updates, save steps",
            CHECKPOINTS,
            flush=True,
        )
    detached = signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    with ExitStack() as stack:
        if not a.dry_run:
            if shutil.disk_usage(root).free < 3 * train.GIB:
                raise OSError("Insufficient disk space for logs")
            stack.enter_context(launcher.interrupt_handler())
            if detached:
                signal.signal(signal.SIGHUP, signal.SIG_IGN)
            reserve(stack, a)
            select_ports(a)
        plans = [plan(case, root, a) for case in a.cases]
        atomic(
            root / "plan.json",
            {
                "source": source,
                "plans": plans,
                "dry_run": a.dry_run,
                "train_zero2": a.train_zero2,
            },
        )
        if a.dry_run:
            print("Dry run only:", root / "plan.json")
            return
        reports = {}
        for p in plans:
            case = p["case"]
            print(
                "Starting",
                case,
                "train",
                p["train"],
                "rollout",
                p["rollout"],
                flush=True,
            )
            if sha(root / "fixed.jsonl") != source["fixed_sha"]:
                raise RuntimeError("Frozen benchmark data changed")
            try:
                result = execute(root, p, a)
            except (
                RuntimeError,
                OSError,
                ValueError,
                KeyError,
                TypeError,
                SafetensorError,
                subprocess.SubprocessError,
            ) as exc:
                traceback.print_exc()
                result = {"case": case, "status": "failed", "reason": str(exc)}
            reports[case] = result
            atomic(root / case / "summary.json", result)
            atomic(root / "summary.json", reports)
            print(case, result, flush=True)
        if any(x["status"] != "ok" for x in reports.values()):
            raise SystemExit(f"One or more tests failed. Inspect {root}/summary.json")


if __name__ == "__main__":
    main()
