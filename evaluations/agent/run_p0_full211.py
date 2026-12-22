"""Repeat C8192 with the original Full-211 checkpoint on a dedicated Reasoner GPU."""
import argparse
import os
from pathlib import Path
import sys

from agent import cli, launcher
from agent.config import ROOT, validate
from agent.documents import select_cases
from agent.evaluation import verify
from agent.logging import read, sha
from agent.retrieval import load_index, check_service
from .compare_locator_v2 import verify_cohort

BASELINE = ROOT / "output/agent/cn5_locator_c_v5c_8192_vs_3072_c24/C8192"
GOLD = ROOT / "output/mmlongbench/docscope_grpo_211_v5c_extract_v3/run_config.json"
OUTPUT = ROOT / "output/agent/p0_c8192_full211_cn7_c24"
PORTS = (18406, 18407)
TUNNEL = "http://127.0.0.1:28405"


def baseline_configuration(tunnel=TUNNEL):
    """Verify the archived C8192 inputs before substituting any trained Reasoner."""
    run = read(BASELINE / "run_config.json")
    verify(BASELINE, run)
    for name, digest in run["snapshot_files"].items():
        if name.startswith("agent/") and name != "agent/launcher.py" and sha(ROOT / name) != digest:
            raise ValueError(f"Agent source differs from C8192: {name}")
    config = run["config"]
    verify_cohort(select_cases(config["samples"], answerable_only=True))
    index = load_index(config["colembed"]["index_dir"], backend="transformers")
    if index["index_id"] != config["colembed"]["index_id"]:
        raise ValueError("Index differs from C8192")
    config["colembed"]["url"] = tunnel
    return config


def configuration():
    config = baseline_configuration()
    identity = read(GOLD)["models"]["full"]
    ckpt = Path(identity["path"])
    weights = {f.name: [f.stat().st_size, f.stat().st_mtime_ns] for f in ckpt.glob("*.safetensors")}
    if (ckpt.name != "checkpoint-211" or sha(ckpt / "model.safetensors.index.json") != identity["index"]
            or not weights or weights != identity["files"]):
        raise ValueError("Full-211 weights differ from the evaluated checkpoint")
    config["roles"]["reasoner"].update(
        url=f"http://127.0.0.1:{PORTS[1]}/v1", model="longdoc-full211",
        checkpoint=str(ckpt), checkpoint_identity=identity,
        metadata={name: sha(ckpt / name) for name in
                  ("config.json", "generation_config.json", "tokenizer.json", "chat_template.jinja")})
    for role in ("locator", "extractor"):
        config["roles"][role]["url"] = f"http://127.0.0.1:{PORTS[0]}/v1"
    return validate(config)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", nargs=2, type=int, default=(6, 7), metavar=("BASE", "REASONER"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if min(args.gpus) < 0 or len(set(args.gpus)) != 2:
        p.error("Pass two distinct GPU IDs")
    base, reasoner = args.gpus
    config = configuration()
    opts = cli.parser().parse_args([
        "eval", "--gpu-ids", str(base), "--ports", str(PORTS[0]),
        "--concurrency-per-replica", "24", "--max-num-seqs", "24",
        "--output-dir", str(OUTPUT), "--document-window", "4"])
    opts.dry_run = args.dry_run
    if not args.dry_run:
        os.environ.update(AGENT_REQUIRE_IDLE="1", AGENT_GPU_WAIT_SECONDS="180",
                          VLLM_USE_FLASHINFER_SAMPLER="0", VLLM_USE_V2_MODEL_RUNNER="0",
                          NCCL_IB_DISABLE="1", NCCL_NET="Socket", OMP_NUM_THREADS="4",
                          HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
        print(f"Checking cn7 retrieval on {TUNNEL}", flush=True)
        os.environ["COLEMBED_RECONNECT_SECONDS"] = "120"
        check_service(config["colembed"])
        print(f"Locator/Extractor GPU {base} | Full-211 Reasoner GPU {reasoner} | 859 questions | {OUTPUT}", flush=True)
    return launcher.launch(opts, config, dedicated_reasoner=(reasoner, PORTS[1]))


if __name__ == "__main__":
    sys.exit(main())
