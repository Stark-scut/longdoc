"""Watch the two DocScope-598 runs and evaluate only their verified final policies."""

import argparse
import fcntl
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import run_grpo_gold_pair as gold

from agent import cli, launcher
from agent.config import ROOT, validate
from agent.logging import atomic, read, sha
from agent.retrieval import check_service
from evaluations.agent import run_p0_full211 as p0

TRAIN = ROOT / "output/docscope_grpo_598"
QUEUE = TRAIN / "eval_296"
LORA = TRAIN / "lora_zero2_20261218_000918_3452218"
FULL = [
    TRAIN / f"full_llm_zero3_296_20261218_{run}"
    for run in ("004501_3535569", "004637_3539697")
]
STEPS = 296
TASKS = {
    "lora_gold": ([0, 1], 18800),
    "lora_agent": ([2, 3], 18810),
    "full_gold": ([4, 5], 18820),
    "full_agent": ([6, 7], 18830),
}
BASE = ROOT.parent.parent / "models/Qwen3.5-9B"
MODES = ("lora", "full")


def output(task):
    mode, kind = task.split("_")
    if kind == "gold":
        return gold.OUTPUT / f"docscope_grpo_598_{mode}296_v5c_extract_v3"
    return ROOT / f"output/agent/docscope_grpo_598_{mode}296_c8192_cn7_c24"


def check_plans():
    plan = read(LORA / "plan.json")
    (item,) = plan["plans"]
    if (
        plan["dry_run"]
        or not plan["train_zero2"]
        or item["case"] != "D2"
        or item["train"] + item["rollout"] != [0, 1, 2, 3]
        or item["steps"] != STEPS
        or item["checkpoints"][-1] != STEPS
        or plan["source"]["training_rows"] != 1184
    ):
        raise ValueError("Unexpected D2 schedule")
    for root in FULL:
        p = read(root / "plan.json")
        if (
            p["dry_run"]
            or p["steps"] != STEPS
            or p["gpus"] != [4, 5, 6, 7]
            or p["source"] != plan["source"]
        ):
            raise ValueError(f"Inconsistent Full training plan: {root}")


def training_status(mode):
    # A second queued Full launcher may have failed to acquire the GPU locks.
    # Its exit must not trigger evaluation or conceal the real training job.
    valid, failed, waiting = [], [], []
    for root in [LORA] if mode == "lora" else FULL:
        summary = root / "summary.json"
        if not summary.is_file():
            waiting.append(root)
            continue
        report = read(summary)
        if mode == "lora":
            report = report["D2"]
        if report.get("status") != "ok" or report.get("steps") != STEPS:
            failed.append(str(root))
            continue
        if mode == "lora":
            ckpt = root / "D2/trainer/checkpoint-296"
            last = report["adapters"][-1]
            if (
                last["step"] != STEPS
                or Path(last["checkpoint"]).resolve() != ckpt.resolve()
                or sha(ckpt / "adapter_model.safetensors") != last["sha256"]
            ):
                raise ValueError("Final LoRA adapter does not match the training audit")
        else:
            ckpt = Path(report["checkpoint"])
            if (
                ckpt.name != "checkpoint-296"
                or ckpt != Path(read(root / "plan.json")["checkpoint"])
                or ckpt.resolve() != (root / "trainer/checkpoint-296").resolve()
                or not report["changed_sync_pairs"]
            ):
                raise ValueError(f"Invalid final Full export: {ckpt}")
        if read(ckpt / "trainer_state.json")["global_step"] != STEPS:
            raise ValueError(f"Invalid step: {ckpt}")
        valid.append(str(ckpt.resolve()))
    if len(valid) > 1:
        raise ValueError("Two successful Full runs, cannot select unambiguously")
    if valid:
        return {"status": "ready", "checkpoint": valid[0]}
    return {"status": "waiting" if waiting else "failed", "failed_runs": failed}


def policy(mode, checkpoint, *, queue=QUEUE):
    """Build one immutable local HF view per policy, shared by both evaluations."""
    folder = queue / mode
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        original, base_id = gold.weights(BASE)
        expected = gold.reasoner_shapes(original)
        if mode == "lora":
            models = gold.checkpoints(BASE, checkpoint)
        else:
            shapes, identity = gold.weights(checkpoint)
            if shapes != expected:
                raise ValueError("Full-LLM weight mismatch")
            models = {"base": base_id, "full": identity}
        dest = folder / "model"
        if dest.exists():
            if (
                read(dest / "policy.json") != models
                or gold.weights(dest)[0] != expected
            ):
                raise ValueError(f"Stale model cache at {dest}")
            return dest, models
        with TemporaryDirectory(dir=folder) as tmp:
            source = checkpoint
            if mode == "lora":
                if shutil.disk_usage(folder).free < 24 * 2**30:
                    raise OSError("Insufficient space for merged LoRA weights")
                source = Path(tmp) / "merged"
                print("Merging final LoRA on CPU", flush=True)
                gold.merge_adapter(BASE, checkpoint, source, models["lora"]["pairs"])
            # Keep the same base tokenizer, generation defaults and image processor.
            view = gold.model_view(BASE, source, Path(tmp) / "model")
            if mode == "lora":
                # Move the merged files, not symlinks to the temporary directory.
                for path in source.glob("model*.safetensors*"):
                    path.replace(view / path.name)
            if gold.weights(view)[0] != expected:
                raise ValueError("Invalid HF view")
            atomic(view / "policy.json", models)
            view.rename(dest)
        return dest, models


def run_gold(task, view, models, *, out=None, gpu_ids=None):
    mode = task.split("_")[0]
    ids, port = TASKS[task]
    if gpu_ids is not None:
        ids = gpu_ids
    out = out or output(task)
    samples, paths, evidence, ref, manifest = gold.cohort()
    if Path(manifest["extractor"]).resolve() != BASE.resolve():
        raise ValueError("Expected the original Qwen3.5-9B extractor")
    args = argparse.Namespace(output_dir=out, concurrency=48)
    gpus = {mode: ids}
    manifest.update(
        models=models,
        gpus=gpus,
        concurrency=args.concurrency,
        launcher=sha(__file__),
        runner=sha(gold.__file__),
    )
    owners = gold.direct.shard_assignments(samples, len(ids), "document")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta = out / "run_config.json"
        if meta.exists() and read(meta) != manifest:
            raise ValueError(f"Changed Reasoner run settings at {meta}")
        atomic(meta, manifest)
        results = {mode: gold.load_rows(out / mode, samples)}
        prompts = gold.PROMPT.read_text(), gold.EXTRACT.read_text()
        for stage, model in (("reasoner", view), ("extract", BASE)):
            jobs = gold.plan(stage, results, owners, gpus, port)
            if jobs:
                gold.run_stage(
                    stage, jobs, {mode: model}, args, evidence, paths, prompts
                )
        gold.report(out, results, ref)
    return read(out / "comparison.json")[mode]


def agent_plan(task, view, identity, tunnel, *, out=None, steps=STEPS, gpu_ids=None):
    mode = task.split("_")[0]
    ids, port = TASKS[task]
    locator, reasoner = ids if gpu_ids is None else gpu_ids
    config = p0.baseline_configuration(tunnel)
    if Path(config["model_path"]).resolve() != BASE.resolve():
        raise ValueError("Wrong Locator base")
    config["roles"]["reasoner"].update(
        url=f"http://127.0.0.1:{port + 1}/v1",
        model=f"longdoc-{mode}{steps}",
        checkpoint=str(view),
        checkpoint_identity=identity,
        metadata={
            key: sha(BASE / key)
            for key in (
                "config.json",
                "tokenizer_config.json",
                "preprocessor_config.json",
                "tokenizer.json",
                "chat_template.jinja",
            )
        },
    )
    for role in ("locator", "extractor"):
        config["roles"][role]["url"] = f"http://127.0.0.1:{port}/v1"
    opts = cli.parser().parse_args(
        [
            "eval",
            "--gpu-ids",
            str(locator),
            "--ports",
            str(port),
            "--concurrency-per-replica",
            "24",
            "--max-num-seqs",
            "24",
            "--output-dir",
            str(out or output(task)),
            "--document-window",
            "4",
        ]
    )
    return opts, validate(config), (reasoner, port + 1)


def run_agent(task, view, models, tunnel, *, out=None, steps=STEPS, gpu_ids=None):
    out = out or output(task)
    opts, config, dedicated = agent_plan(
        task,
        view,
        models[task.split("_")[0]],
        tunnel,
        out=out,
        steps=steps,
        gpu_ids=gpu_ids,
    )
    os.environ["COLEMBED_RECONNECT_SECONDS"] = "120"
    deadline = time.monotonic() + 3600
    while True:
        try:
            check_service(config["colembed"])
            break
        except ValueError as exc:
            if time.monotonic() >= deadline or "different page index" in str(exc):
                raise
            print(f"Waiting for the cn7 ColEmbed tunnel: {exc}", flush=True)
            time.sleep(20)
    rc = launcher.launch(opts, config, dedicated_reasoner=dedicated)
    if rc:
        raise RuntimeError(f"Agent launcher exited with {rc}")
    summary = read(out / "summary.json")
    if (
        not summary["run_finished"]
        or summary["processed"] != 859
        or summary["total"] != 859
    ):
        raise ValueError("Incomplete C8192 evaluation")
    return {
        "total": 859,
        "scored": summary["scored"],
        "errors": summary["errors"],
        "scoring_errors": summary["scoring_errors"],
        "acc_pct": 100 * summary["accuracy"],
        "f1_pct": 100 * summary["f1"],
    }


def worker(task, tunnel):
    mode, kind = task.split("_")
    state = training_status(mode)
    if state["status"] != "ready":
        raise ValueError(f"Training has not passed verification: {state}")
    ckpt = Path(state["checkpoint"])
    print(f"{task} | {ckpt} | GPUs {TASKS[task][0]} | {output(task)}", flush=True)
    with launcher.interrupt_handler():
        view, models = policy(mode, ckpt)
        result = (
            run_gold(task, view, models)
            if kind == "gold"
            else run_agent(task, view, models, tunnel)
        )
        atomic(
            QUEUE / f"{task}.json",
            {"checkpoint": str(ckpt), "output": str(output(task)), "metrics": result},
        )


def start(task, tunnel):
    log = QUEUE / f"{task}.log"
    cmd = [
        sys.executable,
        "-B",
        "-u",
        str(Path(__file__).resolve()),
        "--task",
        task,
        "--tunnel",
        tunnel,
    ]
    with log.open("a") as handle:
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            start_new_session=True,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    print(f"{task} PID={proc.pid} log={log}", flush=True)
    return proc


def supervise(args):
    deadline = time.monotonic() + args.wait_hours * 3600
    states = {}
    jobs = {}
    finished = {}
    old = None
    try:
        while len(finished) < len(TASKS):
            for mode in MODES:
                if states.get(mode, {}).get("status", "waiting") != "waiting":
                    continue
                try:
                    states[mode] = training_status(mode)
                except (ValueError, KeyError, OSError) as exc:
                    states[mode] = {"status": "failed", "reason": repr(exc)}
                if time.monotonic() >= deadline and states[mode]["status"] == "waiting":
                    states[mode] = {"status": "timeout"}
            waiting = any(s["status"] == "waiting" for s in states.values())
            for task in TASKS:
                if task in finished:
                    continue
                state = states[task.split("_")[0]]
                if state["status"] == "waiting" or (waiting and not args.as_ready):
                    continue
                if state["status"] != "ready":
                    finished[task] = {"status": "skipped", "reason": state}
                    continue
                if task not in jobs:
                    jobs[task] = start(task, args.tunnel)
                    continue
                rc = jobs[task].poll()
                if rc is None:
                    continue
                if rc:
                    finished[task] = {
                        "status": "failed",
                        "exit_code": rc,
                        "log": str(QUEUE / f"{task}.log"),
                    }
                else:
                    finished[task] = {"status": "ok", **read(QUEUE / f"{task}.json")}
            report = {
                "training": states.copy(),
                "running": [t for t in jobs if t not in finished],
                "evaluations": finished.copy(),
                "tunnel": args.tunnel,
            }
            if report != old:
                atomic(QUEUE / "summary.json", report)
                print(time.strftime("%F %T"), report, flush=True)
                old = report
            if len(finished) < len(TASKS):
                time.sleep(15)
    finally:
        with launcher.cleanup_guard():
            launcher.stop_groups(
                [p for p in jobs.values() if p.poll() is None], signal.SIGTERM, 90
            )
    return int(any(s["status"] != "ok" for s in finished.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--as-ready",
        action="store_true",
        help="Launch each pair as soon as its own training passes",
    )
    parser.add_argument("--wait-hours", type=int, default=36)
    parser.add_argument("--tunnel", default=p0.TUNNEL)
    parser.add_argument("--task", choices=TASKS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.wait_hours < 1:
        parser.error("Invalid timeout")
    args.tunnel = args.tunnel.rstrip("/")
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        AGENT_REQUIRE_IDLE="1",
        AGENT_GPU_WAIT_SECONDS="3600",
        HF_HUB_OFFLINE="1",
        VLLM_USE_FLASHINFER_SAMPLER="0",
        VLLM_USE_V2_MODEL_RUNNER="0",
        NCCL_IB_DISABLE="1",
        NCCL_NET="Socket",
        OMP_NUM_THREADS="4",
        PYTHONDONTWRITEBYTECODE="1",
    )
    check_plans()
    if args.dry_run:
        print("CPU preflight, no training or inference will start")
        for mode in MODES:
            print(mode, training_status(mode))
        print("Gold", len(gold.cohort()[0]), "questions, concurrency 48 per GPU")
        for task, (gpus, port) in TASKS.items():
            print(task, gpus, port, output(task))
            if task.endswith("agent"):
                _opts, config, dedicated = agent_plan(
                    task, QUEUE / task.split("_")[0] / "model", {}, args.tunnel
                )
                launcher.service_plan(config, [[gpus[0]]], [port], dedicated)
                print("Agent C8192, concurrency 24", config["colembed"]["url"])
        return 0
    if args.task:
        worker(args.task, args.tunnel)
        return 0
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / ".lock").open("a") as lock, launcher.interrupt_handler():
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another evaluation supervisor is already active. Exiting.")
            return 0
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        return supervise(args)


if __name__ == "__main__":
    sys.exit(main())
