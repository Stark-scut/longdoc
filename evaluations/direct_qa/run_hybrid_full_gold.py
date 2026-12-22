"""Run the frozen MMLongBench-Doc v5c comparison for a completed Hybrid Full run."""

import argparse
import fcntl
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import run_grpo_gold_pair as gold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=7)
    parser.add_argument("--concurrency", type=int, default=48)
    parser.add_argument("--port-base", type=int, default=18680)
    parser.add_argument(
        "--run", type=Path, default=gold.ROOT / "output/docscope_grpo_hybrid/full_20261216_161430_29650"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.gpu < 0 or args.concurrency < 1 or not 1024 <= args.port_base <= 65531:
        parser.error("Invalid GPU, concurrency or port")
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", AGENT_REQUIRE_IDLE="1")
    os.environ.setdefault("AGENT_GPU_WAIT_SECONDS", "60")
    out = args.output_dir = args.output_dir.resolve()
    summary = gold.read(args.run / "train_b16/summary.json")["full"]
    if summary["exit_code"] or not summary.get("matched_schedule"):
        raise ValueError("Full training did not pass verification")
    ckpt = Path(summary["checkpoint"]).resolve()
    if gold.read(ckpt / "trainer_state.json")["global_step"] != summary["steps"]:
        raise ValueError("Checkpoint step mismatch")
    samples, paths, evidence, ref, manifest = gold.cohort()
    base = Path(manifest["extractor"]).resolve()
    original, base_id = gold.weights(base)
    trained, full_id = gold.weights(ckpt)
    if trained != gold.reasoner_shapes(original):
        raise ValueError("Unexpected Full checkpoint architecture")
    gpus = {"full": [args.gpu]}
    manifest.update(
        models={"base": base_id, "full": full_id},
        gpus=gpus,
        concurrency=args.concurrency,
        launcher=gold.sha(__file__),
        runner=gold.sha(gold.__file__),
    )
    owners = [0] * len(samples)
    print(f"Full {ckpt} ({len(trained)} tensors)\nExtractor {base}\nOutput {out}")
    print(f"{len(samples)} questions, GPU {args.gpu}, TP=1, concurrency={args.concurrency}")
    if args.dry_run:
        return
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock, gold.launcher.interrupt_handler():
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta = out / "run_config.json"
        if meta.exists() and gold.read(meta) != manifest:
            raise ValueError("Configuration changed. Choose a separate --output-dir.")
        gold.atomic(meta, manifest)
        prompts = gold.PROMPT.read_text(), gold.EXTRACT.read_text()
        results = {"full": gold.load_rows(out / "full", samples)}
        for stage in ("reasoner", "extract"):
            jobs = gold.plan(stage, results, owners, gpus, args.port_base)
            if not jobs:
                continue
            with TemporaryDirectory(dir=out, prefix=".weights-") as tmp:
                model = gold.model_view(base, ckpt, Path(tmp) / "full") if stage == "reasoner" else base
                gold.run_stage(stage, jobs, {"full": model}, args, evidence, paths, prompts)
        gold.report(out, results, ref)


if __name__ == "__main__":
    main()
