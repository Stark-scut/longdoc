"""MMlongBench-Doc Agent comparison: Locator GRPO-128 with the frozen LoRA-962 Reasoner."""

import argparse
import fcntl
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import httpx

from agent import cli, evaluation, launcher, retrieval
from agent.config import ROOT, validate
from agent.documents import select_cases
from agent.logging import atomic, fingerprint, read, sha
from training.locator_grpo import data

from .compare_locator_v2 import verify_cohort
from .locator_rl_metrics import report
from .locator_rl_model import BASE, prepare_locator

# These historical evaluation scripts also import their siblings by filename.
sys.path.insert(0, str(ROOT / "evaluations/direct_qa"))
try:
    import run_agent_baselines_v11 as scoring
finally:
    sys.path.pop(0)

BASELINE = ROOT / "output/docscope_grpo_962/pair_20261218_154754_872356/eval/lora_agent"
TRAIN = ROOT / "output/locator_grpo/rl512_s128"
CHECKPOINT = TRAIN / "trainer/checkpoint-128"
MERGED = ROOT / "output/locator_grpo/models/rl512_s128"
INDEX = "9356451612e988d515697f449f17bd93cf1a7ef97b85a88c00fc5077c0aafe68"
LOCATOR = "longdoc-locator-rl512-s128"


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--gpus", type=int, nargs=4, default=[0, 1, 2, 3])
    parser.add_argument(
        "--reasoner-gpu",
        type=int,
        help="Serve LoRA-962 on a separate cn5 GPU at --port + 4 instead of using cn7",
    )
    parser.add_argument(
        "--concurrency", type=int, default=48, help="Agent slots per Locator replica"
    )
    parser.add_argument(
        "--port", type=int, default=18940, help="First of four local Locator ports"
    )
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Offline metadata and command validation only",
    )
    mode.add_argument(
        "--check-services",
        action="store_true",
        help="GET model cards and index ID, no inference",
    )
    mode.add_argument(
        "--nohup", action="store_true", help="Check and detach the full evaluation"
    )
    args = parser.parse_args(argv)
    if min(args.gpus) < 0 or len(set(args.gpus)) != 4 or args.concurrency < 1:
        parser.error(
            "Expected four different nonnegative GPU IDs and positive per-GPU concurrency"
        )
    local = args.reasoner_gpu is not None
    if local and (args.reasoner_gpu < 0 or args.reasoner_gpu in args.gpus):
        parser.error("--reasoner-gpu must be a separate nonnegative GPU ID")
    if not 1 <= args.port <= 65532 - int(local):
        parser.error("Invalid local vLLM port range")
    args.dedicated = (args.reasoner_gpu, args.port + 4) if local else None
    suffix = "_cn5r" if local else ""
    args.output = (
        args.output
        or ROOT / f"output/agent/locator_rl512_s128_lora962_c{args.concurrency}{suffix}"
    ).resolve()
    for protected in (BASELINE.parent.parent, TRAIN, MERGED, BASE, ROOT / "agent"):
        if (
            args.output == protected
            or protected in args.output.parents
            or args.output in protected.parents
        ):
            parser.error(f"Use a separate evaluation directory outside {protected}")
    return args


def configure(args):
    old = read(BASELINE / "run_config.json")
    evaluation.verify(BASELINE, old)
    for name, digest in old["snapshot_files"].items():
        if name.startswith("agent/") and sha(ROOT / name) != digest:
            raise ValueError(f"Agent source differs from LoRA-962 baseline: {name}")
    cfg = old["config"]
    verify_cohort(select_cases(cfg["samples"], answerable_only=True))
    if not cfg["answerable_only"] or Path(cfg["model_path"]) != BASE:
        raise ValueError("Unexpected baseline cohort or Locator base")
    index = cfg["colembed"]
    if (
        index["index_id"] != INDEX
        or retrieval.load_index(index["index_dir"], backend="transformers")["index_id"]
        != INDEX
    ):
        raise ValueError("Expected the frozen MMlongBench-Doc ColEmbed index")
    index["url"] = os.getenv("COLEMBED_URL", "http://127.0.0.1:28405").rstrip("/")

    roles = cfg["roles"]
    reasoner = roles["reasoner"]
    if (
        reasoner["model"] != "longdoc-lora458"
        or read(Path(reasoner["checkpoint"]) / "policy.json")["lora"]
        != reasoner["checkpoint_identity"]
    ):
        raise ValueError("Unexpected LoRA-962 Reasoner")
    if args.dedicated:
        prepared = Path(read(TRAIN / "run.json")["prepared"])
        if (
            Path(reasoner["checkpoint"]) != data.MERGED
            or data.policy() != read(prepared / "preparation.json")["policy"]
        ):
            raise ValueError("Local LoRA-962 model differs from Locator RL training")
        reasoner["url"] = f"http://127.0.0.1:{args.dedicated[1]}/v1"
    else:
        reasoner["url"] = os.getenv(
            "LOCATOR_REASONER_URL", "http://127.0.0.1:28522/v1"
        ).rstrip("/")
    if scoring.pair.ALIAS != scoring.ALIAS:
        raise ValueError(f"Expected DOCSCOPE_JUDGE_MODEL={scoring.ALIAS}")
    roles["extractor"].update(url=scoring.pair.JUDGE, model=scoring.ALIAS)
    ports = list(range(args.port, args.port + 4))
    local = {f"http://127.0.0.1:{p}/v1" for p in ports}
    remote = {reasoner["url"], roles["extractor"]["url"], index["url"] + "/v1"}
    if len(remote) != 3 or local & remote:
        raise ValueError(
            "Locator, Reasoner, Extractor and ColEmbed require distinct endpoints"
        )
    source = prepare_locator(CHECKPOINT, MERGED, dry_run=True)
    cfg["model_path"] = str(MERGED)
    roles["locator"].update(
        url=f"http://127.0.0.1:{args.port}/v1",
        model=LOCATOR,
        checkpoint_identity=source["lora"],
    )
    opts = cli.parser().parse_args(
        [
            "eval",
            "--gpu-ids",
            ",".join(map(str, args.gpus)),
            "--ports",
            ",".join(map(str, ports)),
            "--concurrency-per-replica",
            str(args.concurrency),
            "--max-num-seqs",
            str(args.concurrency),
            "--document-window",
            "4",
            "--ready-timeout",
            "1800",
            "--output-dir",
            str(args.output),
        ]
    )
    opts.dry_run = args.dry_run
    return opts, validate(cfg)


def check_services(cfg, *, judge_only=False, local_reasoner=False):
    """Read service metadata only. Never accept the DocScope training index."""
    errors = []
    with httpx.Client(timeout=10, trust_env=False) as client:
        for name, expected, minimum in (
            ("reasoner", cfg["roles"]["reasoner"]["checkpoint"], 65536),
            ("extractor", str(BASE), 16384),
        ):
            if name == "reasoner" and (judge_only or local_reasoner):
                continue
            spec = cfg["roles"][name]
            try:
                cards = (
                    client.get(spec["url"] + "/models")
                    .raise_for_status()
                    .json()["data"]
                )
                card = next((m for m in cards if m["id"] == spec["model"]), None)
                if (
                    not card
                    or int(card.get("max_model_len") or 0) < minimum
                    or card.get("root") != expected
                ):
                    raise ValueError(
                        f"expected {spec['model']} from {expected}, context >= {minimum}"
                    )
                print(
                    f"{name} OK  {spec['model']}  {spec['url']}  context={card['max_model_len']}"
                )
            except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
                errors.append(f"{name} {spec['url']}: {exc}")
    if not judge_only:
        try:
            retrieval.check_service(cfg["colembed"])
            print(f"ColEmbed OK  MMlongBench-Doc  {cfg['colembed']['url']}  {INDEX}")
        except ValueError as exc:
            errors.append(
                f"{exc}\nExpected MMlongBench-Doc {INDEX}. On cn5 with a free cn7 GPU, "
                "run bash evaluations/agent/start_cn7_colembed.sh 7. The DocScope service cannot score these documents."
            )
    if errors:
        raise ValueError("\n".join(errors))


def judge_plan(root):
    path = root / "merged.json"
    cases, requests = scoring.pair.cases_for("locator_rl512_agent", path)
    acc = sum(row["old_score"] for row in cases) / len(cases)
    if abs(read(root / "summary.json")["accuracy"] - acc) > 1e-8:
        raise ValueError("Agent ACC differs from the scores sent for v1.1 comparison")
    plan = {
        "mode": "locator_rl512_agent",
        "model": scoring.ALIAS,
        "base_url": scoring.pair.JUDGE,
        "generation": scoring.v11.GENERATION,
        "prompt_sha256": sha(scoring.v11.PROMPTS),
        "source_sha256": sha(path),
        "rows": len(cases),
        "routes": dict(Counter(row["route"] for row in cases)),
        "unique_requests": len(requests),
        "request_set_hash": fingerprint(sorted(requests)),
    }
    return plan, cases, requests


def finish(root, cfg):
    summary = read(root / "summary.json")
    if not summary["run_finished"] or summary["processed"] != 859:
        raise ValueError(f"Agent incomplete. Resume the same command for {root}")
    comparison = report(root, BASELINE)
    current = comparison["locator_rl"]
    official = {
        "checkpoint": str(CHECKPOINT),
        "locator": cfg["roles"]["locator"]["checkpoint_identity"],
        "reasoner": cfg["roles"]["reasoner"]["checkpoint_identity"],
        "merged_sha": sha(root / "merged.json"),
        "metrics": {
            "total": current["total"],
            "scored": current["scored"],
            "errors": summary["errors"],
            "scoring_errors": current["scoring_errors"],
            "acc_pct": 100 * current["accuracy"],
            "f1_pct": 100 * current["f1"],
        },
    }
    atomic(root / "official.json", official)
    print((root / "comparison.md").read_text())
    if summary["scoring_errors"] or any(
        k in summary["stop_reasons"]
        for k in ("network_error", "timeout", "retrieval_error", "http_500")
    ):
        print(
            "WARNING: inspect technical failures in summary.json and samples before interpreting scores."
        )
    plan, cases, requests = judge_plan(root)
    dest = root / "judge_v11"
    if scoring.reuse(requests, plan, False, output=dest):
        check_services(cfg, judge_only=True)
    args = argparse.Namespace(
        offline=False,
        prepare_only=False,
        base_url=plan["base_url"],
        model=plan["model"],
        concurrency=24,
    )
    (result,) = scoring.v11.finish(
        args, dest, dest, plan, cases, requests, title="Locator GRPO-128 + LoRA-962"
    )
    previous = read(BASELINE.parent / "judge/lora_agent/result.json")["metrics"][
        "judge_mean"
    ]
    atomic(
        dest / "result.json",
        {
            "plan": plan,
            "metrics": result,
            "baseline": previous,
            "delta_pp": round(result["judge_mean"] - previous, 3),
        },
    )
    print(f"Judge v1.1 {previous:.3f}% -> {result['judge_mean']:.3f}%")
    print(f"Done. See {root / 'comparison.md'} and {dest / 'summary.md'}")


def completed(root, cfg):
    """Resume scoring without restarting local vLLM after a Judge-only interruption."""
    if not (root / "run_config.json").is_file():
        return False
    evaluation.verify(root, read(root / "run_config.json"), cfg)
    return (root / "summary.json").is_file() and read(root / "summary.json")[
        "run_finished"
    ]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = arguments(argv)
    opts, cfg = configure(args)
    root = args.output
    print(
        f"OUTPUT={root}\nLocator {CHECKPOINT}\ncn5 {args.gpus}, {args.concurrency} slots each, "
        f"{len(args.gpus) * args.concurrency} total. Frozen 859-question MMlongBench-Doc Agent."
    )
    if args.dedicated:
        print(
            f"LoRA-962 verified. Local cn5 GPU {args.reasoner_gpu}, "
            f"{cfg['roles']['reasoner']['url']}, log {root}/server4/server.log"
        )

    def launch():
        return launcher.launch(opts, cfg, dedicated_reasoner=args.dedicated)

    if args.dry_run:
        return launch()
    if args.check_services:
        check_services(cfg, local_reasoner=bool(args.dedicated))
        return 0

    ready = completed(root, cfg)
    if not ready:
        check_services(cfg, local_reasoner=bool(args.dedicated))
        for port in range(args.port, args.port + 4):
            if not launcher.port_available(port):
                raise ValueError(f"Locator port {port} is occupied")
        gpus = args.gpus.copy()
        if args.dedicated:
            gpu, port = args.dedicated
            if not launcher.port_available(port):
                raise ValueError(f"Reasoner port {port} is occupied")
            gpus.append(gpu)
        launcher.check_gpus(gpus)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".locator.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Evaluation already running in {root}") from exc
        if args.nohup:
            # The detached process acquires its own lock for the full run.
            fcntl.flock(lock, fcntl.LOCK_UN)
            cmd = [
                "nohup",
                sys.executable,
                "-B",
                "-u",
                "-m",
                "evaluations.agent.run_locator_rl",
                *[v for v in argv if v != "--nohup"],
            ]
            with (root / "launcher.log").open("a") as log:
                process = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            print(f"PID={process.pid}\ntail -F {root / 'launcher.log'}")
            return 0
        (root / "supervisor.pid").write_text(f"{os.getpid()}\n")
        if not ready:
            source = prepare_locator(CHECKPOINT, MERGED, dry_run=False)
            if source["lora"] != cfg["roles"]["locator"]["checkpoint_identity"]:
                raise ValueError("Locator adapter changed during preparation")
            # Compare the exact evaluation inputs before starting the four services.
            print("Validating MMlongBench-Doc questions, page hashes, OCR and captions")
            opts.prepare_only = True
            launch()
            opts.prepare_only = False
            frozen = read(BASELINE / "run_config.json")["snapshot_files"]
            actual = read(root / "run_config.json")["snapshot_files"]
            if any(
                actual.get(k) != v for k, v in frozen.items() if k.startswith("inputs/")
            ):
                raise ValueError(
                    "Selected questions, OCR, captions or images differ from the LoRA-962 run"
                )
            check_services(cfg, local_reasoner=bool(args.dedicated))
            os.environ.setdefault("COLEMBED_RECONNECT_SECONDS", "240")
            print(f"Starting four Locator replicas. Logs in {root}/server*/server.log")
            code = launch()
            if code:
                return code
        finish(root, cfg)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"Locator evaluation stopped: {exc}")
