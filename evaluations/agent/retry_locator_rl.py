"""Rerun only the MMlongBench-Doc Agent questions affected by ColEmbed timeouts on cn5."""

import argparse
import io
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager, redirect_stdout
from copy import copy, deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from agent import evaluation, launcher
from agent.config import ROOT
from agent.documents import doc_key, select_cases
from agent.logging import atomic, read, sha, stamp
from training.locator_grpo.rollout import launch as local

from . import locator_retry_data as retry
from . import locator_retry_judge as judge
from . import locator_retry_search as search
from . import run_locator_rl as rl

ORIGINAL = ROOT / "output/agent/locator_rl512_s128_lora962_c48_cn5r"
OUTPUT = ORIGINAL.with_name(ORIGINAL.name + "_retry144")


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true", help="Only read local files and validate the plan")
    modes.add_argument("--nohup", action="store_true", help="Start or resume in the background")
    modes.add_argument("--foreground", action="store_true", help="Run in this terminal")
    parser.add_argument(
        "--wait-for-idle",
        action="store_true",
        help="Wait for two successful GPU and port checks 30 seconds apart before starting",
    )
    parser.add_argument(
        "--gpus",
        nargs=5,
        type=int,
        default=[1, 2, 3, 4, 5],
        metavar=("LOCATOR1", "LOCATOR2", "REASONER", "SEARCH", "JUDGE"),
    )
    parser.add_argument("--port", type=int, default=19240, help="Use offsets 0, 1, 4, 5 and 6")
    parser.add_argument("--concurrency", type=int, default=12, help="Agent slots per Locator")
    parser.add_argument("--attempts", type=int, default=2, help="Total rounds for technical failures only")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    if min(args.gpus) < 0 or len(set(args.gpus)) != 5:
        parser.error("Expected five distinct nonnegative GPU IDs")
    if not 1 <= args.port <= 65529 or not 1 <= args.concurrency <= 48 or args.attempts < 1:
        parser.error("Invalid port range, concurrency (1..48) or attempts (<1)")
    args.output = args.output.resolve()
    if (
        args.output == ORIGINAL
        or ORIGINAL in args.output.parents
        or args.output in ORIGINAL.parents
        or (
            args.output.exists()
            and any(p.name != ".lock" for p in args.output.iterdir())
            and not (args.output / "plan.json").is_file()
        )
    ):
        parser.error("Use an empty, separate output directory or resume a previous retry")
    args.dedicated = (args.gpus[2], args.port + 4)
    args.search = local.Service(
        "colembed",
        args.gpus[3],
        args.port + 5,
        [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "evaluations.agent.locator_retry_search",
            "--output",
            str(args.output),
            "--port",
            str(args.port + 5),
        ],
    )
    args.judge = argparse.Namespace(gpu=args.gpus[4], port=args.port + 6, concurrency=24)
    return args


def configure(args):
    # Reuse the old policy, LoRA and index checks. Only loopback URLs may change.
    rl.scoring.pair.JUDGE = f"http://127.0.0.1:{args.judge.port}/v1"
    os.environ["COLEMBED_URL"] = f"http://127.0.0.1:{args.search.port}"
    locators = copy(args)
    locators.gpus = args.gpus[:2]
    opts, cfg = rl.configure(locators)
    opts.ports = f"{args.port},{args.port + 1}"
    opts.max_num_seqs = 48
    frozen = read(ORIGINAL / "run_config.json")
    expected = deepcopy(frozen["config"])
    for role, spec in expected["roles"].items():
        spec["url"] = cfg["roles"][role]["url"]
    expected["colembed"]["url"] = cfg["colembed"]["url"]
    if cfg != expected:
        raise ValueError("Retry differs from the original Agent configuration")
    evaluation.verify(ORIGINAL, frozen)
    targets = retry.select(ORIGINAL)
    judge.verify(ORIGINAL)
    cases = [case for case in read(ORIGINAL / retry.CASES) if case["_sample_index"] in targets]
    opts.indices = ",".join(map(str, sorted(targets)))
    if cases != select_cases(cfg["samples"], opts.indices, answerable_only=True):
        raise ValueError("Selected questions differ from the original snapshot")
    rows, manifest = search.check(rl.INDEX, cases)
    plan = {
        "source": str(ORIGINAL),
        "source_sha": sha(ORIGINAL / "merged.json"),
        "fingerprint": frozen["fingerprint"],
        "index_id": rl.INDEX,
        "config": cfg,
        "timeouts": {str(i): kind for i, kind in targets.items()},
        "questions": rows,
    }
    path = args.output / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError(f"Existing retry uses different sources or ports: {path}")
    print(
        f"OUTPUT={args.output}\nMMlongBench-Doc {len(rows)}/859 questions, "
        f"{len({r['doc_id'] for r in rows})} PDFs. Timeouts {retry.EXPECTED}. Preserve {859 - len(rows)}."
    )
    print(
        f"cn5 Locator GRPO-128 {args.gpus[:2]} x {args.concurrency} slots, "
        f"LoRA-962 Reasoner {args.dedicated[0]}, ColEmbed {args.search.gpu}, "
        f"Qwen3.5-9B Extractor/Judge {args.judge.gpu}. Ports {opts.ports},"
        f"{args.dedicated[1]},{args.search.port},{args.judge.port}"
    )
    return opts, cfg, plan, manifest, set(targets)


def check_inputs(root, pending):
    """A subset has its own snapshot hash. Compare the selected files to the frozen full run."""
    cases = [case for case in read(ORIGINAL / retry.CASES) if case["_sample_index"] in pending]
    docs = {doc_key(case["doc_id"]) for case in cases}
    assets = read(ORIGINAL / retry.ASSETS)
    if read(root / retry.CASES) != cases or read(root / retry.ASSETS) != {doc: assets[doc] for doc in docs}:
        raise ValueError(f"Questions or images differ from original at {root}")
    for name in ("blocks", "captions"):
        file = f"snapshot/inputs/{name}.jsonl"
        with (ORIGINAL / file).open() as source, (root / file).open() as subset:
            for line in source:
                item = json.loads(line)
                doc = Path(item["image_path"]).parent.name if name == "blocks" else doc_key(item["doc_id"])
                if doc in docs and subset.readline() != line:
                    raise ValueError(f"Changed {name} for {doc}")
            if subset.readline():
                raise ValueError(f"Extra {name} in {root}")


def check_resources(args, *, judge_only=False):
    ports = [args.judge.port]
    if not judge_only:
        ports.extend([args.port, args.port + 1, args.dedicated[1], args.search.port])
    for port in ports:
        if not launcher.port_available(port):
            raise ValueError(f"Port {port} occupied. Existing processes will be left untouched.")
    launcher.check_gpus([args.judge.gpu] if judge_only else args.gpus)


def wait_for_idle(args):
    """Wait under the output lock without reserving any individual GPU."""
    stop = args.output / "STOP_WAIT"
    previous = None
    while not stop.exists():
        try:
            with redirect_stdout(io.StringIO()):
                check_resources(args)
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            previous = None
            reason = str(exc)
        else:
            now = time.monotonic()
            if previous is not None and 30 <= now - previous <= 45:
                if stop.exists():
                    break
                local.status(args.output, "starting", gpus=args.gpus)
                print(stamp(), f"GPUs {args.gpus} and ports ready twice. Starting retry.")
                return True
            previous = now
            reason = "All GPUs and ports ready, confirming in 30 seconds"
        local.status(args.output, "waiting", gpus=args.gpus, reason=reason)
        print(stamp(), f"Waiting for GPUs {args.gpus}: {reason}", flush=True)
        for _ in range(6):
            if stop.exists():
                break
            time.sleep(5)
    local.status(args.output, "cancelled")
    print(stamp(), f"Cancelled by {stop}. Remove the marker before waiting again.")
    return False


def wait_for_release(args):
    """Allow a previous attempt's three vLLM instances time to release their ports and GPUs."""
    deadline = time.monotonic() + 90
    ports = (args.port, args.port + 1, args.dedicated[1])
    while time.monotonic() < deadline:
        if all(launcher.port_available(p) for p in ports):
            try:
                launcher.check_gpus(args.gpus[:3])
                return
            except launcher.GPUOccupied:
                pass
        time.sleep(3)
    raise RuntimeError("Previous vLLM resources still busy. Resume after they become idle.")


@contextmanager
def services(args, cfg, plan, manifest, *, judge_only):
    """The native launcher owns Locator and Reasoner. Only own these two extra servers here."""
    root = args.output
    servers = []
    (root / "servers").mkdir(exist_ok=True)
    with (
        TemporaryDirectory(prefix="retry_col_") as cache,
        httpx.Client(trust_env=False, timeout=5) as client,
    ):
        try:
            check_resources(args, judge_only=judge_only)
            if not judge_only:
                print(f"Preparing first searches. See {root}/servers/colembed.log")
                servers.append(local.start(args.search, root, Path(cache)))
            judge_proc = rl.scoring.serve(args.judge, output=root / "servers")
            servers.append(judge_proc)
            launcher.wait_ready(
                [judge_proc], [args.judge.port], {}, 1800, expected_models=[rl.scoring.ALIAS]
            )

            def check():
                if any(proc.poll() is not None for proc in servers):
                    raise RuntimeError(f"Local ColEmbed or Judge stopped. See {root}/servers")

            if not judge_only:
                local.wait_ready(client, [args.search], rl.INDEX, check)
                search.retrieval.verify_initial(root, plan["questions"], manifest)
            rl.check_services(cfg, judge_only=judge_only, local_reasoner=True)

            def audit(folder):
                check()
                metrics = local.health(client, args.search.port, rl.INDEX)
                atomic(folder / "retrieval_metrics.json", metrics)
                print("ColEmbed cumulative metrics", metrics)

            yield audit
        finally:
            with launcher.cleanup_guard():
                launcher.stop_groups(servers, signal.SIGTERM, 15)


def run(args, opts, cfg, plan, manifest, targets):
    root, corrected = args.output, args.output / "corrected"
    pending = targets
    attempts = []
    audit = None
    with ExitStack() as stack:
        for n in range(1, args.attempts + 1):
            folder = root / f"attempt{n}"
            attempts.append(folder)
            opts.output_dir = folder
            opts.indices = ",".join(map(str, sorted(pending)))
            opts.concurrency_per_gpu = args.concurrency if n == 1 else min(4, args.concurrency)
            ready = rl.completed(folder, cfg)
            if not folder.exists():
                local.status(root, "preparing", attempt=n, questions=len(pending))
                # Publish a validated snapshot in one rename, including after interruptions.
                with TemporaryDirectory(dir=root) as tmp:
                    prep = copy(opts)
                    prep.output_dir, prep.prepare_only = Path(tmp), True
                    launcher.launch(prep, cfg, dedicated_reasoner=args.dedicated)
                    check_inputs(Path(tmp), pending)
                    Path(tmp).rename(folder)
            else:
                check_inputs(folder, pending)
            if not ready:
                if audit is None:
                    audit = stack.enter_context(services(args, cfg, plan, manifest, judge_only=False))
                else:
                    wait_for_release(args)
                local.status(root, "running", attempt=n, questions=len(pending))
                print(f"Attempt {n}, {len(pending)} questions, {2 * opts.concurrency_per_gpu} Agent slots")
                code = launcher.launch(opts, cfg, dedicated_reasoner=args.dedicated)
                if code == 130:
                    raise KeyboardInterrupt
                if code:
                    raise RuntimeError(f"Agent exited with {code}. See {folder}/run_status.json")
                audit(folder)
            issues = retry.problems(folder)
            atomic(folder / "technical_failures.json", {str(i): reason for i, reason in issues.items()})
            pending = set(issues)
            print(f"Attempt {n} has {len(pending)} remaining technical failures.")
            if not pending:
                break
        if pending:
            raise RuntimeError(
                f"Unresolved IDs {sorted(pending)}. Inspect {folder}/technical_failures.json, "
                f"then resume with --attempts {args.attempts + 1}. No results combined."
            )
        local.status(root, "scoring")
        retry.combine(ORIGINAL, attempts, corrected)
        if audit is None:
            stack.enter_context(services(args, cfg, plan, manifest, judge_only=True))
        judge.finish(ORIGINAL, corrected, targets, cfg)
    print(f"Updated 859-question results: {corrected}/before_after.json")


def detach(args, argv):
    cmd = [
        "nohup",
        sys.executable,
        "-B",
        "-u",
        "-m",
        "evaluations.agent.retry_locator_rl",
        *["--foreground" if arg == "--nohup" else arg for arg in argv],
    ]
    log = args.output / "launcher.log"
    with log.open("a") as handle:
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(f"PID={proc.pid}\ntail -F {log}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = arguments(argv)
    opts, cfg, plan, manifest, targets = configure(args)
    if args.dry_run:
        output = io.StringIO()
        with redirect_stdout(output):
            launcher.launch(opts, cfg, dedicated_reasoner=args.dedicated)
        preview = json.loads(output.getvalue())
        if preview["total"] != len(targets) or preview["writes"]:
            raise ValueError("Unexpected Agent dry-run plan")
        if args.wait_for_idle:
            print(f"Wait for GPUs {args.gpus} and local ports, two checks 30 seconds apart.")
        print("Offline only. No services or files created.", preview["replicas"])
        return
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    with local.locked(root):
        path = root / "plan.json"
        if path.exists() and read(path) != plan:
            raise ValueError(f"Conflicting run plan: {path}")
        if (root / "corrected/before_after.json").is_file():
            print("Already completed", read(root / "corrected/before_after.json"))
            return
        if args.nohup and not args.wait_for_idle:
            check_resources(args, judge_only=(root / "corrected/repair.json").is_file())
        if not path.exists():
            atomic(path, plan)
        if not args.nohup:
            (root / "supervisor.pid").write_text(f"{os.getpid()}\n")
            with launcher.interrupt_handler():
                try:
                    while True:
                        if args.wait_for_idle and not wait_for_idle(args):
                            return
                        try:
                            run(args, opts, cfg, plan, manifest, targets)
                            break
                        except launcher.GPUOccupied as exc:
                            if not args.wait_for_idle:
                                raise
                            # The services context releases our own children before retrying.
                            print(stamp(), f"GPU taken during startup. Waiting again. {exc}")
                except KeyboardInterrupt:
                    local.status(root, "interrupted")
                    return 130
                except (Exception, SystemExit) as exc:
                    local.status(root, "failed", error=str(exc))
                    raise
                local.status(root, "finished")
    if args.nohup:
        detach(args, argv)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, OSError, httpx.HTTPError) as exc:
        sys.exit(f"Locator retry stopped: {exc}")
