"""Start a single cn7 Reasoner or the existing DocScope ColEmbed server from cn5."""

import argparse
import json
import os
import shlex
import subprocess

import httpx

from agent import launcher, retrieval
from agent.logging import read, sha
from training.docscope_grpo import structured_judge
from training.docscope_grpo.index_docscope import plan_for, valid_shard

from . import data, gold_infer
from .session import REASONER

LOCAL, REMOTE = 28522, 18522
SEARCH_PORT = 28406
SEARCH = f"http://127.0.0.1:{SEARCH_PORT}"
PYTHON = "/media/data5/leizh/longdoc/.venv_grpo/bin/python"
SSH = [
    "ssh",
    "-o",
    "ServerAliveInterval=30",
    "-o",
    "ServerAliveCountMax=3",
    "-o",
    "ExitOnForwardFailure=yes",
]

# cn7 may have a separate filesystem. Check both locations before transferring sharded weights.
REMOTE_CHECK = """
import csv, hashlib, json, socket, subprocess, sys
from importlib.metadata import version
from pathlib import Path

gpu, port, source, cache, raw = sys.argv[1:]
files = json.loads(raw)
def query(fields):
    text = subprocess.check_output(["nvidia-smi", fields, "--format=csv,noheader,nounits"], text=True, timeout=15)
    return list(csv.reader(text.splitlines(), skipinitialspace=True))
with socket.socket() as s:
    s.bind(("127.0.0.1", int(port)))
busy = {r[0] for r in query("--query-compute-apps=gpu_uuid") if r}
for i, uuid, name, free, util in query("--query-gpu=index,uuid,name,memory.free,utilization.gpu"):
    if i == gpu and "3090" in name and uuid not in busy and int(free) >= 23000 and int(util) < 5:
        break
else:
    sys.exit(f"cn7 GPU {gpu} must be an idle 3090 with at least 23000 MiB free")
print("cn7 vLLM", version("vllm"), name, "GPU", gpu, "free MiB", free, file=sys.stderr)
def matches(root):
    for filename, (size, digest) in files.items():
        f = Path(root) / filename
        if not f.is_file() or f.stat().st_size != size:
            return False
        if digest and hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            return False
    return True
model = next((d for d in (source, cache) if matches(d)), None)
if model is None:
    Path(cache).mkdir(parents=True, exist_ok=True)
print(json.dumps([uuid, model]))
"""


def command(model, context, concurrency):
    cfg = gold_infer.config(REMOTE)
    cfg.update(model_path=str(model), max_model_len=context)
    cfg["roles"] = {"locator": cfg["roles"]["reasoner"]}
    # Locator may submit more images than the 12-image Gold screening set.
    cfg["server"].update(
        max_images=128,
        gpu_memory_utilization=0.93,
        max_num_batched_tokens=2048,
        mm_processor_cache_gb=0,
        enforce_eager=True,
        enable_prefix_caching=True,
    )
    cmd = launcher.server_command(cfg, REMOTE, concurrency, tensor_parallel_size=1)
    cmd[0] = PYTHON
    cmd[cmd.index("--default-chat-template-kwargs") + 1] = '{"enable_thinking":false}'
    return cmd + ["--mamba-cache-mode", "align"]


def reasoner(args, policy):
    host = os.environ.get("REASONER_SSH_HOST", "leizh@cn7")
    cache = data.OUT / "cn7" / f"lora458-{policy[:16]}"
    files = {
        p.name: [p.stat().st_size, None if p.suffix == ".safetensors" else sha(p)]
        for p in data.MERGED.iterdir()
        if p.is_file()
    }
    forward = f"127.0.0.1:{LOCAL}:127.0.0.1:{REMOTE}"
    print(f"cn7 GPU {args.gpu}, TP=1, {REASONER}, {forward}")
    if args.dry_run:
        print("Source", data.MERGED, "remote cache", cache)
        print(shlex.join(command(cache, args.context, args.concurrency)))
        return

    def inspect():
        args_remote = [
            PYTHON,
            "-B",
            "-c",
            REMOTE_CHECK,
            str(args.gpu),
            str(REMOTE),
            str(data.MERGED),
            str(cache),
            json.dumps(files),
        ]
        output = subprocess.check_output([*SSH, host, shlex.join(args_remote)], text=True)
        return json.loads(output.strip().splitlines()[-1])

    if not launcher.port_available(LOCAL):
        raise SystemExit(f"cn5 port {LOCAL} is busy. Check the current tunnel.")
    uuid, model = inspect()
    if model is None:
        print(f"Syncing the merged LoRA-962 checkpoint to {host}:{cache}")
        # Dereference tokenizer and config symlinks to the cn5 base model.
        subprocess.run(
            [
                "rsync",
                "-aL",
                "--partial",
                "--info=progress2",
                "-e",
                shlex.join(SSH),
                f"{data.MERGED}/",
                f"{host}:{cache}/",
            ],
            check=True,
        )
        uuid, model = inspect()
    if model not in (str(data.MERGED), str(cache)):
        raise SystemExit("Incomplete or mismatched cn7 checkpoint")
    env = [
        "env",
        f"CUDA_VISIBLE_DEVICES={uuid}",
        "CUDA_DEVICE_ORDER=PCI_BUS_ID",
        "OMP_NUM_THREADS=4",
        "VLLM_WORKER_MULTIPROC_METHOD=spawn",
        "VLLM_USE_FLASHINFER_SAMPLER=0",
        "VLLM_USE_V2_MODEL_RUNNER=0",
        "HF_HUB_OFFLINE=1",
        "TRANSFORMERS_OFFLINE=1",
        "TOKENIZERS_PARALLELISM=false",
        "PYTHONDONTWRITEBYTECODE=1",
    ]
    cmd = shlex.join(env + command(model, args.context, args.concurrency))
    script = (
        "set -eo pipefail\ncd /media/data5/leizh/longdoc\n"
        f'log="locator_reasoner_gpu{args.gpu}_$(date +%Y%m%d_%H%M%S).log"\n'
        'echo "cn7 log: $PWD/$log"\n' + cmd + ' 2>&1 | tee "$log"'
    )
    print(f"Serving {model} at http://127.0.0.1:{LOCAL}/v1 on cn5")
    os.execvp("ssh", [*SSH, "-tt", "-L", forward, host, shlex.join(["bash", "-c", script])])


def colembed(args, plan):
    """Serve the completed cn5 index from the same /media/data5 path on cn7."""
    root = data.PACK.parent / "cn7"
    index = root / "index" / plan["index_id"]
    if not args.dry_run:
        try:
            manifest = retrieval.load_index(index, backend="transformers")
            if manifest["index_id"] != plan["index_id"]:
                raise ValueError("Wrong DocScope index ID")
            for doc in plan["documents"]:
                if not valid_shard(plan, index, doc):
                    raise ValueError(f"Missing or invalid ColEmbed shard for {doc}")
        except (OSError, ValueError, KeyError) as exc:
            raise SystemExit(
                f"{exc}\nRun on cn5: bash training/locator_grpo/index.sh --gpus 1 5 6 7"
            ) from exc
        if not launcher.port_available(28406):
            raise SystemExit("cn5 port 28406 is busy. Check the current ColEmbed tunnel.")

    select = (
        f"from training.docscope_grpo.index_docscope import choose_gpu; print(choose_gpu('{args.gpu}'))"
    )
    service = [
        PYTHON,
        "-B",
        "-u",
        "-m",
        "evaluations.agent.serve_colembed",
        "--backend",
        "nvidia",
        "--model-dir",
        plan["model"]["path"],
        "--index-dir",
        str(index),
        "--port",
        "18406",
        "--gpu-cache-gib",
        "2",
    ]
    script = (
        f"set -eo pipefail\ncd {shlex.quote(str(data.R))}\n"
        "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false\n"
        f"gpu=$({shlex.join([PYTHON, '-B', '-c', select])})\n"
        'export CUDA_VISIBLE_DEVICES="$gpu" CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4\n'
        f"{shlex.join(service)} 2>&1 | tee -a {shlex.quote(str(root / 'index_service.log'))}"
    )
    host = os.environ.get("COLEMBED_SSH_HOST", "leizh@cn7")
    cmd = [*SSH, "-tt", "-L", "127.0.0.1:28406:127.0.0.1:18406", host, shlex.join(["bash", "-c", script])]
    print(f"DocScope {index}, cn7 GPU {args.gpu}, cn5 {SEARCH}")
    if args.dry_run:
        print(shlex.join(cmd))
        return
    os.execvp("ssh", cmd)


def check_services(index_id):
    """Check all three forwarded services without generating any model output."""
    errors = []
    models = [
        ("Reasoner", f"http://127.0.0.1:{LOCAL}/v1", REASONER, 32768),
        (
            "Judge",
            os.getenv("DOCSCOPE_JUDGE", structured_judge.URL).rstrip("/"),
            os.getenv("DOCSCOPE_JUDGE_MODEL", structured_judge.MODEL),
            16384,
        ),
    ]
    with httpx.Client(timeout=10, trust_env=False) as client:
        for role, url, alias, minimum in models:
            try:
                result = client.get(f"{url}/models").raise_for_status().json()["data"]
                card = next((m for m in result if m["id"] == alias), None)
                if card is None:
                    raise ValueError(f"expected {alias}, got {[m['id'] for m in result]}")
                context = card.get("max_model_len")
                if context is not None and int(context) < minimum:
                    raise ValueError(f"{alias} context {context} is below {minimum}")
                print(f"{role} OK: {alias}, context={context}, {url}")
            except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
                errors.append(f"{role} ({alias}, {url}): {exc}")
    try:
        retrieval.check_service({"url": SEARCH, "index_id": index_id})
        print(f"ColEmbed OK: DocScope {index_id}, {SEARCH}")
    except ValueError as exc:
        errors.append(str(exc))
    if errors:
        raise RuntimeError("Check the cn7 services and SSH tunnels:\n" + "\n".join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name, gpu in [("reasoner", 6), ("colembed", 7)]:
        sub = modes.add_parser(name)
        sub.add_argument("gpu", type=int, nargs="?", default=gpu)
        sub.add_argument("--dry-run", action="store_true", help="Local metadata only, no SSH or GPU")
        if name == "reasoner":
            sub.add_argument("--context", choices=(32768, 65536), type=int, default=65536)
            sub.add_argument("--concurrency", type=int, default=16)
    modes.add_parser("check", help="Check Reasoner, Judge and DocScope ColEmbed without inference")
    args = parser.parse_args()
    prepared = read(data.OUT / "docscope_512/preparation.json")
    if args.mode == "check":
        try:
            check_services(prepared["index_id"])
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        return
    if args.gpu < 0:
        parser.error("GPU ID must be nonnegative")
    if args.mode == "colembed":
        plan = plan_for(data.PACK)
        if plan["index_id"] != prepared["index_id"]:
            raise SystemExit("DocScope index differs from the 512-question run")
        return colembed(args, plan)
    if not 1 <= args.concurrency <= 2048:
        parser.error("Expected concurrency from 1 to 2048")
    if data.policy() != prepared["policy"]:
        raise SystemExit("LoRA-962 policy differs from the 512-question run")
    reasoner(args, prepared["policy"])


if __name__ == "__main__":
    main()
