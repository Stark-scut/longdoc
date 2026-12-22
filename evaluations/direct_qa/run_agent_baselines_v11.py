"""Rejudge the archived C8192 and P0 Agent runs on one local cn5 GPU."""

import argparse
import fcntl
import os
import signal
import subprocess
import sys
from collections import Counter
from pathlib import Path

import run_grpo_962 as pair
from agent import launcher
from agent.logging import atomic, fingerprint, read, sha
from evaluations.agent import run_p0_full211 as p0

v11 = pair.v11
MODEL = v11.ROOT.parent.parent / "models/Qwen3.5-9B"
ALIAS = "p2-extract-v3"
OUTPUT = v11.ROOT / "output/agent/judge_v11_qwen35_9b_859"
PREVIOUS = v11.ROOT / "output/docscope_grpo_962/pair_20261218_154754_872356/eval/judge"


def prepare(args):
    if pair.ALIAS != ALIAS:
        raise SystemExit(f"Unset DOCSCOPE_JUDGE_MODEL to use the original {ALIAS} judge")
    cases, requests, sources = [], {}, {}
    for name, folder in (("C8192", p0.BASELINE), ("P0-Full-211", p0.OUTPUT)):
        path = folder / "merged.json"
        rows, batch = pair.cases_for(name, path)
        acc = sum(row["old_score"] for row in rows) / len(rows)
        if abs(acc - read(folder / "summary.json")["accuracy"]) > 1e-8:
            raise ValueError(f"Original ACC mismatch for {name}")
        print(f"{name}  n={len(rows)}  original ACC={100*acc:.3f}%  requests={len(batch)}")
        cases.extend(rows)
        requests.update(batch)
        sources[name] = sha(path)
    plan = dict(mode="agent_baselines", model=ALIAS, base_url=args.base_url,
                generation=v11.GENERATION, prompt_sha256=sha(v11.PROMPTS), source_sha256=sources,
                rows=len(cases), routes=dict(Counter(row["route"] for row in cases)),
                unique_requests=len(requests), request_set_hash=fingerprint(sorted(requests)))
    return plan, cases, requests


def reuse(requests, plan, dry_run, *, output=None):
    # Request IDs include the full message, model alias and generation parameters.
    # Keep the previous run read-only and reparse cached replies before copying.
    archived = PREVIOUS / "lora_agent/plan.json"
    previous = read(archived) if archived.exists() else {}
    compatible = all(previous.get(k) == plan[k] for k in ("model", "generation", "prompt_sha256"))
    cache = (output or OUTPUT) / "cache"
    reused = local = 0
    for key, (_, size) in requests.items():
        dest = cache / (key + ".json")
        src = PREVIOUS / "cache" / dest.name
        if dest.exists():
            local += 1
        elif compatible and src.exists():
            record = read(src)
            fields = v11.parse_verdict(record["attempts"][-1]["raw"], size)
            if record["request_id"] != key or any(record[k] != v for k, v in fields.items()):
                raise ValueError(f"Invalid archived verdict {src}")
            if not dry_run:
                atomic(dest, record)
            reused += 1
    missing = len(requests) - local - reused
    print(f"Unique={len(requests)} local={local} reused={reused} pending={missing}")
    return missing


def serve(args, *, output=None):
    if not (MODEL / "config.json").is_file():
        raise FileNotFoundError(MODEL)
    if not launcher.port_available(args.port):
        raise SystemExit(f"Port {args.port} is busy. Choose a different --port.")
    os.environ.update(AGENT_REQUIRE_IDLE="1", AGENT_GPU_WAIT_SECONDS="0")
    launcher.check_gpus([args.gpu])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_USE_V2_MODEL_RUNNER="0",
               VLLM_USE_FLASHINFER_SAMPLER="0", OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    # Mirror the frozen --extract profile of start_cn7_judge.sh.
    cmd = [
        sys.executable, "-B", "-u", "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(MODEL), "--served-model-name", ALIAS,
        "--host", "127.0.0.1", "--port", str(args.port), "--dtype", "bfloat16",
        "--tensor-parallel-size", "1", "--max-model-len", "16384",
        "--max-num-seqs", str(args.concurrency), "--max-num-batched-tokens", "4096",
        "--gpu-memory-utilization", "0.90", "--limit-mm-per-prompt", '{"image":0,"video":0}',
        "--enforce-eager", "--seed", "0", "--enable-chunked-prefill", "--enable-prefix-caching",
        "--mamba-cache-mode", "align", "--chat-template-content-format", "openai",
        "--reasoning-parser", "qwen3", "--default-chat-template-kwargs", '{"enable_thinking":false}',
    ]
    log = (output or OUTPUT) / "server0/server.log"
    log.parent.mkdir(exist_ok=True)
    print(f"Starting {MODEL} on GPU {args.gpu}, port {args.port}, log {log}")
    with log.open("a") as f:
        return subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)


def run_local(args, output, plan, cases, requests, *, title):
    """Use the same local Judge profile and lifecycle for frozen-answer experiments."""
    manifest = output / "plan.json"
    if manifest.exists() and read(manifest) != plan:
        raise SystemExit(f"Judge plan differs from {manifest}. Check sources and --port.")
    pending = reuse(requests, plan, args.dry_run, output=output)
    if args.dry_run:
        return
    servers = []
    with launcher.interrupt_handler():
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        try:
            if pending:
                servers.append(serve(args, output=output))
                launcher.wait_ready(servers, [args.port], {}, 900, expected_models=[ALIAS])
            results = v11.finish(args, output, output, plan, cases, requests, title=title)
            atomic(output / "result.json", dict(plan=plan, metrics=results))
        finally:
            if servers:
                with launcher.cleanup_guard():
                    launcher.stop_groups(servers, signal.SIGTERM, 30)


def run(args):
    run_local(args, OUTPUT, *prepare(args), title="Agent C8192 与 P0 · MMLongBench-Doc v1.1")


def launch(description, output, run_job, *, port):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--port", type=int, default=port)
    parser.add_argument("--dry-run", action="store_true", help="CPU-only validation without writes")
    args = parser.parse_args()
    if not 0 < args.port < 65536 or not 0 < args.concurrency <= 4096:
        parser.error("Invalid --port or --concurrency")
    args.base_url = f"http://127.0.0.1:{args.port}/v1"
    args.model, args.prepare_only, args.offline = ALIAS, False, False
    if args.dry_run:
        return run_job(args)
    if args.gpu is None or args.gpu < 0:
        parser.error("Specify one idle cn5 A6000 with --gpu")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"A baseline judge job is already running in {output}")
        run_job(args)


def main():
    launch(__doc__, OUTPUT, run, port=28786)


if __name__ == "__main__":
    main()
