"""Launch DocScope Locator GRPO with the smoke subset or a verified Gold selection."""

import argparse
import json
import os
import shlex
import signal
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import httpx

from agent import launcher
from agent.logging import atomic, fingerprint, read, sha
from agent.retrieval import check_service, rank_pages
from training.docscope_grpo import hybrid_pair as pair
from training.docscope_grpo import structured_judge, train

from . import checks, cn7, data
from . import prepare as dataset
from .session import REASONER, config

HERE = Path(__file__).resolve().parent
PORTS = {"search": 18521, "reason": 18522, "rollout": 18523, "group": 51253}
LAYOUTS = {
    4: {"index": [3], "search": [3], "reason": [3], "rollout": [2], "train": [0, 1]},
    6: {"index": [5], "search": [5], "reason": [4], "rollout": [2, 3], "train": [0, 1]},
}
CN7_CONTEXT = 32768
CN7_IMAGES = 32


def cn7_layout(ids):
    """The last two GPUs run independent rollout replicas."""
    if len(ids) not in (4, 6) or len(set(ids)) != len(ids) or min(ids) < 0:
        raise ValueError("--gpu-ids expects 4 or 6 distinct nonnegative physical IDs on cn5")
    return {"train": ids[:-2], "rollout": ids[-2:]}


def budgets(devices):
    return (data.CONTEXT, data.MAX_IMAGES) if "search" in devices else (CN7_CONTEXT, CN7_IMAGES)


def flags(values):
    return [
        part
        for k, v in values.items()
        for part in ("--" + k, str(v).lower() if isinstance(v, bool) else str(v))
    ]


def local_services(plan, ports):
    cfg = config(ports["search"], ports["reason"], plan["index_id"])
    cfg.update(model_path=str(data.MERGED), max_model_len=32768)
    cfg["roles"] = {"locator": cfg["roles"]["reasoner"]}
    cfg["server"].update(gpu_memory_utilization=0.62, mm_processor_cache_gb=0, enable_prefix_caching=False)
    reason = launcher.server_command(cfg, ports["reason"], 4)
    reason[reason.index("--default-chat-template-kwargs") + 1] = '{"enable_thinking":false}'
    search = pair.PY + [
        "evaluations.agent.serve_colembed",
        "--backend",
        "nvidia",
        "--model-dir",
        plan["model"]["path"],
        "--index-dir",
        str(data.index_dir(plan)),
        "--port",
        str(ports["search"]),
        "--gpu-cache-gib",
        "0.5",
    ]

    return {"index": pair.PY + ["training.locator_grpo.data"], "search": search, "reason": reason}


def commands(root, plan, ports, steps, resume, devices=LAYOUTS[4], reward_mode="f2"):
    world = len(devices["train"])
    remote = "search" not in devices
    context, images = budgets(devices)
    # Reuse the local Reasoner LoRA base flags. Keep vLLM engine settings on
    # the standalone rollout server and replace both the dataset and the ORM.
    pairs = train.arguments("lora", steps, root / "trainer", fixed_data=root / "fixed.jsonl")
    args = {k.removeprefix("--"): v for k, v in zip(pairs[::2], pairs[1::2], strict=True)}
    args.update(
        enable_thinking=True,
        preserve_thinking=True,
        disable_ignore_empty_think=True,
        max_length=context,
        max_completion_length=data.TURN,
        loss_scale="default",
        external_plugins=HERE / "locator_train.py",
        reward_funcs={"f2": "locator_f2", "joint_v1": "locator_joint_v1"}[reward_mode],
        callbacks="locator_probe",
        generation_batch_size=data.BATCH,
        gradient_accumulation_steps=data.BATCH // world,
        freeze_llm=False,
        padding_free=False,
        overlong_filter=False,
        deepspeed="zero2",
        gradient_checkpointing_kwargs='{"use_reentrant":false}',
        offload_model=False,
        offload_optimizer=False,
        sleep_level=0,
        async_generate=False,
        save_steps=min(32 if remote else 5, steps),
        save_only_model=False,
        save_total_limit=4 if remote else 3,
        vllm_mode="server",
        vllm_gpu_memory_utilization=0.80,
        vllm_max_model_len=context,
        vllm_limit_mm_per_prompt=json.dumps(
            {"image": {"count": images, "width": 1024, "height": 1024}, "video": 0}
        ),
        vllm_max_num_seqs=data.ROLLOUT_SEQS,
    )
    server = {
        k: args.pop(k)
        for k in list(args)
        if k.startswith("vllm_") and k not in {"vllm_mode", "vllm_enable_lora"}
    }
    server.update(
        {
            k: args[k]
            for k in ("model", "model_type", "torch_dtype", "enable_thinking", "preserve_thinking", "seed")
        }
    )
    server.update(
        host="127.0.0.1",
        port=ports["rollout"],
        vllm_use_async_engine=True,
        vllm_enable_lora=False,
        vllm_data_parallel_size=len(devices["rollout"]),
        multi_turn_scheduler="docscope_locator",
        max_turns=15,
        external_plugins=HERE / "locator_rollout.py",
    )
    args.update(
        vllm_server_host="127.0.0.1",
        vllm_server_port=ports["rollout"],
        vllm_server_group_port=ports["group"],
        vllm_server_timeout=1800,
        vllm_server_pass_dataset=True,
    )
    if resume:
        args.update(
            resume_from_checkpoint=resume, resume_only_model=False, ignore_data_skip=False, load_args=False
        )
    return {
        **({} if remote else local_services(plan, ports)),
        "rollout": pair.PY + ["swift.cli.rollout", *flags(server)],
        "train": pair.PY
        + [
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={world}",
            "--module",
            "swift.cli.rlhf",
            *flags(args),
        ],
    }


def prepare(root, steps, resume, ports, devices, prepared=None):
    remote = "search" not in devices
    if remote:
        prepared = prepared or dataset.DEFAULT
        ports = dict(ports, reason=cn7.LOCAL, search=cn7.SEARCH_PORT)
    context, images = budgets(devices)
    rows, plan = dataset.load(prepared) if prepared else data.select()
    mode = "joint_v1" if prepared else "f2"
    versions = {
        k: version(k)
        for k in ("ms-swift", "vllm", "torch", "transformers", "deepspeed", "peft", "trl", "xgrammar")
    }
    if (versions["ms-swift"], versions["vllm"], versions["deepspeed"]) != (
        "4.5.0",
        "0.24.0+cu129",
        "0.19.9",
    ):
        raise RuntimeError(f"Use .venv_grpo_ds0199: {versions}")
    files = [
        *HERE.glob("*.py"),
        *(
            data.R / "agent" / (k + ".py")
            for k in (
                "client",
                "config",
                "documents",
                "evidence",
                "loop",
                "reasoner",
                "reasoner_json_recovery",
                "retrieval",
                "status",
                "tools",
            )
        ),
        data.R / "agent/prompts/locator_v2.txt",
        data.R / "agent/prompts/reasoner_v5c.txt",
        data.D / "stage2_blocks_cache.jsonl",
        train.HERE / "train.py",
        train.HERE / "docscope_lora_probe.py",
    ]
    layout = {k: len(v) for k, v in devices.items()}
    identity = fingerprint(
        [
            mode,
            layout,
            context,
            images,
            rows,
            plan["index_id"],
            versions,
            data.policy(),
            {str(p): sha(p) for p in files},
        ]
    )
    start, adapter = (
        checks.checkpoint(resume, identity, expected_world=len(devices["train"])) if resume else (0, None)
    )
    if not start < steps <= len(rows) // 4:
        raise ValueError(f"Set --steps to a total between {start + 1} and {len(rows) // 4}")
    run = {
        "ports": ports,
        "steps": steps,
        "start": start,
        "adapter_before": adapter,
        "identity": identity,
        "versions": versions,
        "devices": devices,
        "cn7": remote,
        "context": context,
        "max_images": images,
        "reward_mode": mode,
        "commands": commands(root, plan, ports, steps, resume, devices, mode),
    }
    if prepared:
        run["prepared"] = str(prepared.resolve())
        run["selection_sha"] = sha(prepared / "summary.json")
    print(
        f"DocScope {len(rows)} questions, {len(plan['documents'])} PDFs, "
        f"{sum(len(d['pages']) for d in plan['documents'].values())} pages, "
        f"steps {start + 1}..{steps}, LoRA-962 checkpoint-458, reward={mode}",
        flush=True,
    )
    if remote:
        print(
            f"cn5 train {devices['train']}, rollout {devices['rollout']}, context={context}, images={images}. "
            f"cn7 Reasoner localhost:{ports['reason']}, ColEmbed localhost:{ports['search']}, "
            f"Judge {os.getenv('DOCSCOPE_JUDGE', structured_judge.URL)}",
            flush=True,
        )
    return rows, plan, run


def ready(kind, run, plan, jobs):
    ports = run["ports"]
    cfg = config(ports["search"], ports["reason"], plan["index_id"])
    url = f"http://127.0.0.1:{ports[kind]}"
    deadline = time.monotonic() + 1800
    with httpx.Client(base_url=url, trust_env=False, timeout=5) as client:
        while time.monotonic() < deadline:
            alive(jobs)
            try:
                if kind == "search" and client.get("/health").is_success:
                    check_service(cfg["colembed"])
                    key = next(iter(plan["documents"]))
                    rank_pages(
                        cfg["colembed"], key, "document", 1, range(len(plan["documents"][key]["pages"]))
                    )
                    break
                if kind == "reason":
                    resp = client.get("/v1/models")
                    if resp.is_success and REASONER in [x["id"] for x in resp.json()["data"]]:
                        break
                if kind == "rollout" and client.get("/health/").is_success:
                    world = client.get("/get_world_size/").raise_for_status().json()
                    engine = client.post("/get_engine_type/").raise_for_status().json()
                    if (
                        world["world_size"] != len(run["devices"]["rollout"])
                        or not engine["enable_multi_turn"]
                        or engine["enable_lora"]
                        or engine["engine_type"] != "AsyncLLMEngine"
                    ):
                        raise ValueError(f"Wrong rollout server: {world} {engine}")
                    break
            except httpx.TransportError:
                pass
            time.sleep(2)
        else:
            raise TimeoutError(f"Check {kind}.log")
    print(f"{kind} ready on {url}", flush=True)


def alive(jobs):
    for name, proc in jobs.items():
        if name != "train" and proc.poll() is not None:
            raise RuntimeError(f"{name} exited with {proc.returncode}. Inspect {name}.log")


def execute(root, run, plan, stage):
    jobs = {}

    def start(name):
        env = {}
        if name == "train" and not {"PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"} & os.environ.keys():
            env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
        jobs[name] = pair.start(
            run["commands"][name],
            run["devices"][name],
            root / (name + ".log"),
            LOCATOR_RUN=str(root),
            HF_DATASETS_CACHE=str(root / "cache/hf"),
            MODELSCOPE_CACHE=str(root / "cache"),
            **env,
        )
        return jobs[name]

    with launcher.interrupt_handler():
        try:
            if run.get("cn7"):
                if stage != "train":
                    start("rollout")
            else:
                if stage != "train":
                    proc = start("index")
                    if proc.wait():
                        raise RuntimeError("ColEmbed indexing failed. Inspect index.log")
                    del jobs["index"]
                    start("rollout")
                    start("search")
                ready("search", run, plan, jobs)
                if stage != "train":
                    start("reason")
                ready("reason", run, plan, jobs)
            ready("rollout", run, plan, jobs)
            if run.get("cn7"):
                cn7.check_services(plan["index_id"])
            if stage == "servers":
                print(
                    f"Run bash training/locator_grpo/train.sh --output {shlex.quote(str(root))}", flush=True
                )
                while True:
                    alive(jobs)
                    time.sleep(3)
            proc = start("train")
            while proc.poll() is None:
                time.sleep(3)
                if proc.poll() is None:
                    alive(jobs)
            if proc.returncode:
                raise RuntimeError("Training failed. Inspect train.log and rollout.log")
        finally:
            with launcher.cleanup_guard():
                launcher.stop_groups(list(jobs.values())[::-1], signal.SIGTERM, 20)
    summary = checks.check(root)
    atomic(root / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        epilog="Run the local test suite with bash training/locator_grpo/run.sh --cpu-test",
    )
    ap.add_argument("--stage", choices=["all", "servers", "train"], default="all")
    ap.add_argument("--gpus", type=int, choices=LAYOUTS, help="Use GPUs 0..3 (default) or 0..5")
    ap.add_argument(
        "--cn7", action="store_true", help="Use DocScope-512 and forwarded Reasoner, ColEmbed and Judge"
    )
    ap.add_argument(
        "--gpu-ids",
        nargs="+",
        type=int,
        help="With --cn7, cn5 IDs in train then rollout order. Default 0 1 2 3 4 5",
    )
    ap.add_argument("--output", type=Path)
    ap.add_argument("--prepared", type=Path, help="Verified prepare.sh output. Enables joint_v1 reward")
    ap.add_argument(
        "--steps", type=int, help="Total steps including resumed steps. Default 8 for --cn7, otherwise 2"
    )
    ap.add_argument("--resume", type=Path, help="Full step checkpoint from this launcher")
    ap.add_argument("--dry-run", action="store_true", help="Only inspect local metadata and print commands")
    ap.add_argument("--port-offset", type=int, default=0)
    ap.add_argument("--check", type=Path, help="Offline check of a finished run directory")
    a = ap.parse_args()
    if a.check:
        os.environ["DOCSCOPE_CACHE"] = str(a.check.resolve())
        print(json.dumps(checks.check(a.check.resolve()), indent=2))
        return
    if a.stage == "train" and not a.output:
        ap.error("Provide --output from rollout.sh")
    if a.stage == "train" and (a.prepared or a.cn7 or a.gpu_ids):
        ap.error("Set --cn7, --gpu-ids and --prepared on rollout.sh. train.sh reads the recorded run")
    if a.gpu_ids and not a.cn7:
        ap.error("--gpu-ids requires --cn7")
    if a.cn7 and a.gpus:
        ap.error("Use --gpu-ids with --cn7 instead of the local --gpus layout")
    if a.steps is None:
        a.steps = 8 if a.cn7 else 2
    root = (
        a.output or data.OUT / (datetime.now().strftime("job_%Y%m%d_%H%M%S") + f"_{os.getpid()}")
    ).resolve()
    print("OUTPUT=" + str(root), flush=True)
    if a.stage == "train":
        run = read(root / "run.json")
        if a.gpus and run["devices"] != LAYOUTS[a.gpus]:
            ap.error("GPU layout must match rollout.sh")
        plan = read(root / "pages.json")
        if (root / "train.log").exists() or (root / "trainer").exists():
            ap.error("Use a fresh output and --resume to continue")
    else:
        ports = {k: v + a.port_offset for k, v in PORTS.items()}
        if not all(1 <= v <= 65535 for v in ports.values()):
            ap.error("Invalid port offset")
        try:
            devices = cn7_layout(a.gpu_ids or list(range(6))) if a.cn7 else LAYOUTS[a.gpus or 4]
        except ValueError as exc:
            ap.error(str(exc))
        rows, plan, run = prepare(
            root, a.steps, a.resume.resolve() if a.resume else None, ports, devices, a.prepared
        )
    devices = run["devices"]
    if a.dry_run:
        print(run["versions"])
        for k, cmd in run["commands"].items():
            print(k, devices[k], shlex.join(cmd))
        return
    if run.get("cn7"):
        try:
            cn7.check_services(plan["index_id"])
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        # Exercise the real DocScope search route before allocating local GPUs.
        cfg = config(run["ports"]["search"], run["ports"]["reason"], plan["index_id"])
        key = next(iter(plan["documents"]))
        rank_pages(cfg["colembed"], key, "document", 1, range(len(plan["documents"][key]["pages"])))
    os.environ["AGENT_REQUIRE_IDLE"] = "1"
    roles = {"servers": tuple(k for k in devices if k != "train"), "train": ("train",), "all": devices}[
        a.stage
    ]
    launcher.check_gpus(sorted({gpu for role in roles for gpu in devices[role]}))
    for key, port in run["ports"].items():
        if run.get("cn7") and key in {"search", "reason"}:
            continue
        if (a.stage != "train" or key == "group") and not launcher.port_available(port):
            raise RuntimeError(f"Port {port} busy. Use --port-offset for a new job")
    if a.stage != "train":
        root.mkdir(parents=True, exist_ok=False)
        data.write_rows(root, rows)
        atomic(root / "pages.json", plan)
        names = ["fixed.jsonl", "gold.json", "pages.json"]
        if run["reward_mode"] == "joint_v1":
            atomic(root / "answers.json", {r["qid"]: dataset.reference(r) for r in rows})
            names.append("answers.json")
        run["inputs"] = {name: sha(root / name) for name in names}
        atomic(root / "run.json", run)
    checks.check_inputs(root, run)
    if run.get("reward_mode") == "joint_v1":
        os.environ["DOCSCOPE_CACHE"] = str(root)
        if not run.get("cn7"):
            with httpx.Client(trust_env=False, timeout=10) as client:
                structured_judge.from_env(client, root).check_model()
    execute(root, run, plan, a.stage)


if __name__ == "__main__":
    main()
