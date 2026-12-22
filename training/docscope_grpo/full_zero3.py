"""DocScope Full-LLM on four colocated ZeRO-3 ranks. Five steps unless --full-run is given."""

import argparse
import math
import os
import shutil
import signal
import statistics
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime
from importlib import metadata
from itertools import pairwise
from pathlib import Path

import psutil
from safetensors import safe_open

from agent import launcher
from agent.logging import atomic, read, sha
from training.reasoner_rl.docscope import jsonl, lines

from . import hybrid_pair as pair
from . import lora_bench as bench
from . import train
from .docscope_pages import ROOT
from .lora_checks import performance
from .lora_metrics import CompletionTracker

STEPS = 5
EXPORT = Path("/media/data4/leizh/docscope_grpo_598")


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs=4, required=True)
    parser.add_argument(
        "--dry-run", action="store_true", help="CPU file checks and plan only"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--hybrid-v2",
        action="store_true",
        help="Use structured DocScope and the frozen cn7 judge",
    )
    parser.add_argument(
        "--full-run", action="store_true", help="One fixed epoch including padding"
    )
    parser.add_argument(
        "--after-smoke", type=Path, help="Wait for this five-step smoke run to pass"
    )
    args = parser.parse_args(argv)
    if args.after_smoke is not None and not args.full_run:
        parser.error("--after-smoke requires --full-run")
    if len(set(args.gpus)) != 4 or min(args.gpus) < 0:
        parser.error("Specify four distinct physical GPU IDs")
    args.auto = False
    return args


def prepare(root):
    # Use the exact D2 stress order, not the full epoch's row order.
    source = bench.prepare(root)
    for file, key in (("fixed.jsonl", "fixed_sha"), ("fixed.audit.jsonl", "audit_sha")):
        path = root / file
        rows = list(lines(path))[: STEPS * 4]
        if len(rows) != STEPS * 4:
            raise ValueError("Incomplete D2 smoke data")
        jsonl(path, rows)
        source[key] = sha(path)
    audit = list(lines(root / "fixed.audit.jsonl"))
    rows = list(lines(root / "fixed.jsonl"))
    if len({r["qid"] for r in audit}) != 20:
        raise ValueError("Expected 20 unique questions")
    for row in rows:
        for image in row["images"]:
            if not Path(image).is_file():
                raise FileNotFoundError(image)
    if audit[4]["est_tokens"] != 8175 or audit[12]["n_images"] != 12:
        raise ValueError("Missing longest and maximum-image inputs")
    return source


def make_plan(root, folder, ids, *, full_run=False, hybrid_v2=False):
    if hybrid_v2:
        from .structured_training import SAVE_AT, configure_reward
        from .structured_training import prepare as prepare_v2

        source = prepare_v2(root, full_run)
        steps = source["steps"]
    else:
        steps = bench.TRAIN_STEPS if full_run else STEPS
        source = bench.prepare(root, train_zero2=True) if full_run else prepare(root)
    swift_config = metadata.distribution("ms-swift").locate_file(
        "swift/config/zero3.json"
    )
    config = read(swift_config)
    zero = config["zero_optimization"]
    if (
        zero["stage"] != 3
        or zero["offload_param"]["device"] != "none"
        or not zero["stage3_gather_16bit_weights_on_model_save"]
    ):
        raise RuntimeError("Unexpected ms-swift ZeRO-3 defaults")
    zero["offload_optimizer"] = {"device": "cpu", "pin_memory": True}
    config["zero_force_ds_cpu_optimizer"] = True
    ds_path = root / "zero3_cpuadam.json"
    atomic(ds_path, config)
    flags = train.arguments(
        "full_llm", steps, folder, fixed_data=root / "fixed.jsonl", quantity_bm25=True
    )
    # The older Full-LLM callback specifically requires FSDP2. Use a ZeRO-3 guard.
    i = flags.index("--fsdp")
    flags[i : i + 2] = ["--deepspeed", str(ds_path)]
    flags[flags.index(str(train.HERE / "docscope_hybrid_plugin.py"))] = str(
        train.HERE / "docscope_zero3_probe.py"
    )
    if hybrid_v2:
        configure_reward(flags, full_run)
    for key, value in {
        "callbacks": "docscope_zero3_probe",
        "gradient_checkpointing": "true",
        "gradient_accumulation_steps": 4,
        "vllm_max_num_seqs": 4,
    }.items():
        flags[flags.index("--" + key) + 1] = str(value)
    flags += [
        "--gradient_checkpointing_kwargs",
        '{"use_reentrant":false}',
        "--generation_batch_size",
        "16",
        "--async_generate",
        "false",
        # Swift's temporary rollout offloads are separate from ZeRO CPUAdam.
        "--offload_optimizer",
        "false",
        "--offload_model",
        "false",
        "--vllm_enable_lora",
        "false",
    ]
    cmd = pair.PY + [
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=4",
        "--module",
        "swift.cli.rlhf",
        *flags,
    ]
    return {
        "gpus": ids,
        "source": source,
        "steps": steps,
        "save_at": list(SAVE_AT) if hybrid_v2 and full_run else [steps],
        "batch": 16,
        "train": cmd,
        "ds_sha": sha(ds_path),
        "checkpoint": str(folder / f"checkpoint-{steps}"),
    }


def cpuadam_check():
    """Build once before distributed initialization and exercise a CPU tensor."""
    import torch
    from deepspeed.ops.adam import DeepSpeedCPUAdam

    p = torch.nn.Parameter(torch.tensor([1.0, 2.0], device="cpu"))
    opt = DeepSpeedCPUAdam([p], lr=1e-3)
    p.grad = torch.tensor([1.0, 0.0], device="cpu")
    opt.step()
    if not 0 < p[0].item() < 1 or opt.state[p]["exp_avg"].device.type != "cpu":
        raise RuntimeError("CPUAdam update failed")
    print("CPUAdam update passed", flush=True)


def tensor_shapes(folder):
    index = read(folder / "model.safetensors.index.json")["weight_map"]
    shards = defaultdict(list)
    for key, filename in index.items():
        shards[filename].append(key)
    shapes = {}
    for file, keys in shards.items():
        with safe_open(folder / file, framework="pt", device="cpu") as tensors:
            for key in keys:
                shapes[key] = tensors.get_slice(key).get_shape()
    return shapes


def verify_export(folder, steps=STEPS, save_at=None):
    wanted = {folder / f"checkpoint-{s}" for s in (save_at or [steps])}
    if set(folder.glob("checkpoint-*")) != wanted or any(
        not (p / "config.json").is_file() for p in wanted
    ):
        raise RuntimeError(f"Expected HF checkpoints {wanted}")
    # Transformers does not load Qwen's optional multi-token prediction head.
    expected = {
        k: v for k, v in tensor_shapes(train.BASE).items() if not k.startswith("mtp.")
    }
    if any(tensor_shapes(p) != expected for p in wanted):
        raise ValueError("Incomplete full model or shape mismatch")
    train.verify(folder, "full_llm", steps)
    return len(expected)


def summarize(root, plan, elapsed):
    from .docscope_zero3_probe import check_event

    steps = plan["steps"]
    folder = root / "trainer"
    events = list(lines(folder / "probe.jsonl"))
    logs = [r for r in lines(folder / "logging.jsonl") if "grad_norm" in r]
    if len(logs) != steps or [e["step"] for e in events] != list(range(1, steps + 1)):
        raise ValueError(f"Expected exactly {steps} completed steps")
    for event, log in zip(events, logs, strict=True):
        check_event(event)
        if not all(math.isfinite(log[k]) for k in ("loss", "grad_norm", "reward")):
            raise ValueError("Nonfinite training metric")
    refreshes = sum(
        a["ranks"][0]["weights"] != b["ranks"][0]["weights"]
        for a, b in pairwise(events)
    )
    if not refreshes:
        raise ValueError("No change detected in successive vLLM weight samples")
    quality = CompletionTracker(root).finish(events, logs, plan.get("save_at", [steps]))
    samples = list(lines(root / "resources.jsonl"))
    devices = {}
    for gpu in plan["gpus"]:
        values = [s["gpu"][str(gpu)] for s in samples if str(gpu) in s.get("gpu", {})]
        devices[gpu] = {
            "samples": len(values),
            "mean_util_pct": statistics.mean(x[1] for x in values) if values else None,
            "peak_mib": max((x[0] for x in values), default=None),
        }
    return {
        "status": "ok",
        "steps": steps,
        "checkpoint": plan["checkpoint"],
        "verified_tensors": verify_export(folder, steps, plan.get("save_at")),
        "changed_sync_pairs": refreshes,
        "grad_norm": [r["grad_norm"] for r in logs],
        "quality": quality,
        "gpu": devices,
        "sampling_errors": sum("error" in s for s in samples),
        "train_with_startup_and_save_s": elapsed,
        f"steps_3_to_{steps}": performance(events[2:], logs, 16),
    }


def execute(root, folder, args, plan):
    reward_env = {}
    if plan.get("source", {}).get("reward") == "docscope_hybrid_v2":
        from .structured_training import reward_environment

        reward_env = reward_environment(root)
    with ExitStack() as stack:
        detached = signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
        stack.enter_context(launcher.interrupt_handler())
        if detached:
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        bench.reserve(stack, args)
        if psutil.virtual_memory().available < 190 * train.GIB:
            raise OSError(
                "Insufficient host memory for CPUAdam, gradients and model export"
            )
        folder.mkdir(parents=True, exist_ok=False)
        if (
            shutil.disk_usage(folder).free
            < 45 * len(plan.get("save_at", [1])) * train.GIB
        ):
            raise OSError("Insufficient disk space for full HF export")
        (root / "trainer").symlink_to(folder, target_is_directory=True)
        print("Checking CPUAdam in a single CPU process before torchrun", flush=True)
        cmd = [
            sys.executable,
            "-B",
            "-u",
            "-c",
            "from training.docscope_grpo.full_zero3 import cpuadam_check; cpuadam_check()",
        ]
        warmup = pair.start(cmd, [], root / "cpuadam.log", DS_ACCELERATOR="cpu")
        try:
            if warmup.wait(timeout=1200):
                raise RuntimeError(f"CPUAdam failed, inspect {root}/cpuadam.log")
        finally:
            if warmup.poll() is None:
                with launcher.cleanup_guard():
                    launcher.stop_groups([warmup], signal.SIGTERM, 10)
        launcher.check_gpus(args.gpus)
        if (
            sha(root / "fixed.jsonl") != plan["source"]["fixed_sha"]
            or sha(root / "zero3_cpuadam.json") != plan["ds_sha"]
        ):
            raise RuntimeError("Data or configuration changed before launch")
        start = time.monotonic()
        jobs = []
        try:
            jobs.append(
                pair.start(plan["train"], args.gpus, root / "train.log", **reward_env)
            )
            bench.monitor(root, jobs, args.gpus, plan["steps"], CompletionTracker(root))
        finally:
            with launcher.cleanup_guard():
                launcher.stop_groups(jobs, signal.SIGTERM, 20)
        elapsed = time.monotonic() - start
    print("Training process finished, checking the exported weights on CPU", flush=True)
    return summarize(root, plan, elapsed)


def wait_for_smoke(path, plan, *, dry_run=False):
    previous = read(path / "plan.json")
    if (
        previous["steps"] != STEPS
        or previous["dry_run"]
        or previous["gpus"] != plan["gpus"]
    ):
        raise ValueError("Expected a real five-step smoke run on the same GPUs")
    if previous["ds_sha"] != plan["ds_sha"] or any(
        previous["source"][key] != plan["source"][key]
        for key in ("source_sha", "reward_sha", "protocol_sha", "prompt_sha")
    ):
        raise ValueError("Smoke data, reward, prompt or DeepSpeed settings differ")
    if dry_run:
        return
    print("Waiting for smoke validation in", path, flush=True)
    deadline = time.monotonic() + 3600
    while not (path / "summary.json").is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"No smoke summary in {path} within one hour")
        time.sleep(5)
    result = read(path / "summary.json")
    if (
        result.get("status") != "ok"
        or result.get("steps") != STEPS
        or not result.get("changed_sync_pairs")
    ):
        raise RuntimeError(f"Smoke did not pass. Check {path}/summary.json")
    print(
        f"Smoke passed. Starting {plan['steps']} steps from the original base model.",
        flush=True,
    )


def main(argv=None):
    args = options(argv)
    prefix = "full_llm_zero3_296" if args.full_run else "full_llm_zero3_smoke"
    if args.hybrid_v2:
        from .structured_answers import OUT

        prefix = "full_llm_zero3_458" if args.full_run else "full_llm_zero3_smoke"
    tag = f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
    root = (args.output_dir or (OUT if args.hybrid_v2 else ROOT) / tag).resolve()
    root.mkdir(exist_ok=False, parents=True)
    folder = (
        EXPORT.with_name("docscope_grpo_962") if args.hybrid_v2 else EXPORT
    ) / root.name
    print("Run directory", root, "checkpoint directory", folder, flush=True)
    try:
        if (
            metadata.version("deepspeed") != "0.19.9"
            or metadata.version("ms-swift") != "4.5.0"
        ):
            raise RuntimeError("Use the cn5 .venv_grpo_ds0199 environment")
        plan = make_plan(
            root, folder, args.gpus, full_run=args.full_run, hybrid_v2=args.hybrid_v2
        )
        if args.after_smoke:
            plan["after_smoke"] = str(args.after_smoke.resolve())
        atomic(root / "plan.json", {**plan, "dry_run": args.dry_run})
        if args.after_smoke:
            wait_for_smoke(args.after_smoke, plan, dry_run=args.dry_run)
        if args.dry_run:
            print("Plan only", root / "plan.json")
            return
        result = execute(root, folder, args, plan)
    except (Exception, KeyboardInterrupt) as exc:
        atomic(
            root / "summary.json",
            {"status": "failed", "reason": repr(exc), "folder": str(folder)},
        )
        raise
    atomic(root / "summary.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
