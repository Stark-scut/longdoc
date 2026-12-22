"""Launch one DocScope-962 comparison on cn5 and evaluate only verified final policies."""

import argparse
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from agent import launcher
from agent.config import ROOT
from agent.logging import atomic, read, sha

from .structured_answers import OUT
from .structured_training import SAVE_AT

HERE = Path(__file__).resolve().parent
EVAL = [sys.executable, "-B", "-u", str(ROOT / "evaluations/direct_qa/run_grpo_962.py")]
GPUS = {"lora": [0, 1, 2], "full": [3, 4, 5, 6]}
# Keep each evaluation on its own trainer's cards even if the other job is still running.
EVAL_GPUS = {
    f"{mode}_{kind}": ids[:-2] if kind == "gold" else ids[-2:]
    for mode, ids in GPUS.items()
    for kind in ("gold", "agent")
}
TASKS = list(EVAL_GPUS)
FINAL = SAVE_AT[-1]
INVALID_RESULT = (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError)


def train_dir(root, mode):
    # The Full launcher uses the basename for its second disk as well.
    return root / ("lora" if mode == "lora" else f"full_{root.name}")


def command(root, name):
    if name in GPUS:
        script, flag = (
            ("run_lora_bench.sh", "--train-zero2")
            if name == "lora"
            else ("run_full_zero3.sh", "--full-run")
        )
        return [
            "bash",
            str(HERE / script),
            "--foreground",
            flag,
            "--hybrid-v2",
            "--gpus",
            *map(str, GPUS[name]),
            "--output-dir",
            str(train_dir(root, name)),
        ]
    task = name.removeprefix("judge_")
    return [
        *EVAL,
        "--root",
        str(root),
        "--task",
        task,
        *(["--judge"] if name != task else []),
    ]


def check_plan(folder, mode, *, dry=False):
    plan = read(folder / "plan.json")
    source = plan["source"]
    manifest = OUT / "bm25/manifest.json"
    if (
        plan["dry_run"] != dry
        or source["source_sha"] != sha(manifest)
        or source["fixed_sha"] != read(manifest)["fixed_sha"]
        or sha(folder / "fixed.jsonl") != source["fixed_sha"]
        or source["reward"] != "docscope_hybrid_v2"
        or source["steps"] != FINAL
    ):
        raise ValueError(f"Unexpected inputs at {folder}")
    if mode == "lora":
        (p,) = plan["plans"]
        rollout = p["commands"]["rollout"]
        if (
            not plan["train_zero2"]
            or p["case"] != "D2"
            or p["train"] != GPUS[mode][:2]
            or p["rollout"] != GPUS[mode][2:]
            or rollout[rollout.index("--vllm_tensor_parallel_size") + 1] != "1"
            or rollout[rollout.index("--vllm_data_parallel_size") + 1] != "1"
            or rollout[rollout.index("--vllm_max_num_seqs") + 1] != "16"
            or p["checkpoints"] != list(SAVE_AT)
        ):
            raise ValueError("Unexpected LoRA plan")
        flags = p["commands"]["train"]
    else:
        if plan["gpus"] != GPUS[mode] or plan["save_at"] != list(SAVE_AT):
            raise ValueError("Unexpected Full plan")
        flags = plan["train"]
    for key, value in {
        "max_steps": FINAL,
        "save_steps": SAVE_AT[0],
        "save_only_model": "true",
        "save_strategy": "steps",
        "freeze_vit": "true",
        "freeze_aligner": "true",
        "num_generations": 4,
        "generation_batch_size": 16,
        "max_length": 9216,
        "max_completion_length": 1024,
        "reward_funcs": source["reward"],
        "vllm_mode": "server" if mode == "lora" else "colocate",
    }.items():
        if flags[flags.index("--" + key) + 1] != str(value):
            raise ValueError(f"{folder}: invalid --{key}")
    return plan


def verified(root, mode):
    folder = train_dir(root, mode)
    plan = check_plan(folder, mode)
    info = read(folder / "summary.json")
    if mode == "lora":
        info = info["D2"]
    if info["status"] != "ok" or info["steps"] != FINAL:
        raise ValueError(f"Training did not pass verification at {folder}")
    trainer = folder / ("D2/trainer" if mode == "lora" else "trainer")
    for step in SAVE_AT:
        ckpt = (trainer / f"checkpoint-{step}").resolve(strict=True)
        if read(ckpt / "trainer_state.json")["global_step"] != step:
            raise ValueError(f"Invalid checkpoint step at {ckpt}")
    if mode == "lora":
        last = info["adapters"][-1]
        if (
            last["step"] != FINAL
            or Path(last["checkpoint"]).resolve() != ckpt
            or sha(ckpt / "adapter_model.safetensors") != last["sha256"]
        ):
            raise ValueError("Final LoRA adapter audit mismatch")
    elif (
        info["checkpoint"] != plan["checkpoint"]
        or Path(info["checkpoint"]).resolve() != ckpt
        or not info["changed_sync_pairs"]
    ):
        raise ValueError("Invalid Full export or no rollout weight refresh")
    return ckpt, info["quality"]["overall"]


def dry_run():
    with TemporaryDirectory(prefix="docscope962-") as tmp:
        root = Path(tmp)
        sources = []
        for mode in GPUS:
            subprocess.run([*command(root, mode), "--dry-run"], cwd=ROOT, check=True)
            sources.append(check_plan(train_dir(root, mode), mode, dry=True)["source"])
        if sources[0] != sources[1]:
            raise ValueError("Training sources differ")
        print(
            "LoRA train",
            GPUS["lora"][:2],
            "rollout",
            GPUS["lora"][2:],
            "TP=1 DP=1 max_num_seqs=16 | Full train",
            GPUS["full"],
        )
        print(
            "Same inputs, reward and Judge:",
            sources[0]["fixed_sha"],
            sources[0]["judge_model"],
        )
        subprocess.run([*EVAL, "--root", tmp, "--dry-run"], cwd=ROOT, check=True)
        print("CPU checks passed. Save", SAVE_AT, "evaluate only", FINAL)


def collect(root, name, results):
    if name in GPUS:
        checkpoint, quality = verified(root, name)
        source = read(train_dir(root, name) / "plan.json")["source"]
        if "source" in results and results["source"] != source:
            raise ValueError("Different training data or reward between runs")
        results.update(source=source)
        results[name] = {"checkpoint": str(checkpoint), "quality": quality}
        return
    task = name.removeprefix("judge_")
    mode, kind = task.split("_")
    expected = results[mode]["checkpoint"]
    out = root / "eval" / task
    path = (out / mode if kind == "gold" else out) / "merged.json"
    if name == task:
        record = read(out / "official.json")
        if record["checkpoint"] != expected or record["merged_sha"] != sha(path):
            raise ValueError(f"Inconsistent official results for {task}")
    else:
        record = read(root / "eval/judge" / task / "result.json")
        plan = record["plan"]
        if plan["checkpoint"] != expected or plan["source_sha256"] != sha(path):
            raise ValueError(f"Inconsistent v1.1 results for {task}")
    results[name] = record["metrics"]


def report(root, state, results, running):
    atomic(
        root / "summary.json",
        {
            "state": state,
            "results": results,
            "pids": {k: p.pid for k, p in running.items()},
        },
    )
    lines = [
        "# DocScope-962 · checkpoint-458",
        "",
        "| 模型与评测 | 题数 | 原协议 ACC % | 原协议 F1 % | v1.1 Judge 均分 % | Judge 满分题数 | 原协议计分题数 | 评分异常 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for task in TASKS:
        if task not in results:
            continue
        rec = results[task]
        judged = results.get("judge_" + task, {})
        lines.append(
            f"| {task} | {rec['total']} | {rec['acc_pct']:.3f} | {rec['f1_pct']:.3f} | "
            f"{judged.get('judge_mean', '—')} | {judged.get('full_credit', '—')} | "
            f"{rec.get('scored', rec.get('complete', '—'))} | {rec.get('scoring_errors', 0)} |"
        )
    lines.extend(
        [
            "",
            (
                "gold 采用 838 道可答题，agent 采用 C8192 的 859 道可答题。两套评分共享每题的生成结果。"
                "v1.1 使用原标签和 Qwen3.5-9B，列表题按元素 F1 计分。"
            ),
            "",
            "| 任务 | 状态 |",
            "|---|---|",
        ]
    )
    lines.extend(f"| {name} | {status} |" for name, status in state.items())
    tmp = root / "summary.md.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(root / "summary.md")


def start(root, name):
    log = root / (name + ".log")
    with log.open("a") as handle:
        process = subprocess.Popen(
            command(root, name),
            cwd=ROOT,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    print(f"START {name} PID={process.pid} log={log}", flush=True)
    return process


def dependencies(name):
    if name in GPUS:
        return ()
    if name.startswith("judge_"):
        return (name.removeprefix("judge_"),)
    return (name.split("_")[0],)


def supervise(root, resume):
    # Completion of one trainer releases only its own cards. Hold v1.1
    # requests until both synced GRPO jobs stop competing for the frozen Judge.
    state = {k: "waiting" for k in [*GPUS, *TASKS, *("judge_" + t for t in TASKS)]}
    running, results, retry_at = {}, {}, {}
    attempts = Counter()
    if resume:
        for mode in GPUS:
            try:
                collect(root, mode, results)
                state[mode] = "ok"
            except INVALID_RESULT as exc:
                state[mode] = "failed"
                print(f"Cannot evaluate {mode}: {exc!r}", flush=True)
    try:
        while True:
            before = state.copy()
            for name, p in list(running.items()):
                rc = p.poll()
                if rc is None:
                    continue
                del running[name]
                if rc != 0 and name not in GPUS and attempts[name] < 2:
                    retry_at[name] = time.monotonic() + 60
                    state[name] = "waiting"
                    print(f"RETRY {name} rc={rc} in 60s", flush=True)
                    continue
                try:
                    if rc != 0:
                        raise RuntimeError(f"exit {rc}")
                    collect(root, name, results)
                    state[name] = "ok"
                    print("DONE", name, results[name], flush=True)
                except INVALID_RESULT as exc:
                    state[name] = "failed"
                    print(f"FAILED {name}: {exc!r}. See {root}/{name}.log", flush=True)
            for name, status in state.items():
                if status != "waiting" or retry_at.get(name, 0) > time.monotonic():
                    continue
                deps = [state[d] for d in dependencies(name)]
                if any(x in {"blocked", "failed"} for x in deps):
                    state[name] = "blocked"
                    continue
                if any(x != "ok" for x in deps):
                    continue
                if resume and name not in GPUS:
                    try:
                        collect(root, name, results)
                        state[name] = "ok"
                        continue
                    except FileNotFoundError:
                        pass
                    except INVALID_RESULT as exc:
                        state[name] = "failed"
                        print(f"Cannot reuse {name}: {exc!r}", flush=True)
                        continue
                if name.startswith("judge_") and any(
                    k in GPUS or k.startswith("judge_") for k in running
                ):
                    continue
                attempts[name] += 1
                running[name] = start(root, name)
                state[name] = "running"
            if before != state:
                report(root, state, results, running)
            if not running and "waiting" not in state.values():
                break
            time.sleep(3)
    finally:
        if running:
            with launcher.cleanup_guard():
                launcher.stop_groups(list(running.values()), signal.SIGTERM, 90)
            for key in running:
                state[key] = "interrupted"
            running.clear()
        report(root, state, results, running)
    print("Summary", root / "summary.md", state, flush=True)
    return int(any(x != "ok" for x in state.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--start", type=Path)
    group.add_argument("--resume-eval", type=Path)
    args = parser.parse_args()
    if args.dry_run:
        dry_run()
        return 0
    if args.preflight:
        status = subprocess.run([*EVAL, "--check-services"], cwd=ROOT, check=False)
        if status.returncode:
            return status.returncode
        os.environ["AGENT_GPU_WAIT_SECONDS"] = "0"
        launcher.check_gpus([gpu for ids in GPUS.values() for gpu in ids])
        return 0
    root = (args.start or args.resume_eval).resolve()
    if root.parent != OUT.resolve() or not root.name.startswith("pair_"):
        parser.error(f"Expected a pair directory under {OUT}")
    if args.start:
        with (root / "started").open("x") as handle:
            handle.write(str(os.getpid()))
    elif not (root / "started").exists():
        parser.error("Unrecognized pair directory")
    with launcher.interrupt_handler():
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        return supervise(root, bool(args.resume_eval))


if __name__ == "__main__":
    sys.exit(main())
