"""Evaluate P3 or P4 on the P2 gold cohort using the shared cn7 extractor."""
import argparse
import fcntl
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import httpx
import run_grpo_gold_pair as gold
import run_p2_gold as remote


PILOT = Path("/media/data4/leizh/docscope_grpo_pilot")
EXPERIMENTS = {
    "p3": ("p3_llm_aligner211", PILOT / "p3_llm_aligner_20261217_121127_2287024/checkpoint-211",
           [0, 1, 2, 3], 18700),
    "p4": ("p4_full_t1_211", PILOT / "p4_full_t1_20261217_114551_2239130/full/checkpoint-211",
           [4, 5, 6, 7], 18710),
}


def wait_extractor(seconds):
    deadline = time.monotonic() + seconds
    while True:
        try:
            remote.check_extractor()
            return
        except httpx.HTTPError as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f"Check cn7 extractor and tunnel at {remote.URL}") from exc
            print(f"Waiting for {remote.URL} ({remaining:.0f}s left): {exc}")
            time.sleep(min(10, remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--gpus", type=int, nargs="+")
    parser.add_argument("--concurrency", type=int, default=48, help="Per Reasoner GPU")
    parser.add_argument("--extract-concurrency", type=int, default=4, help="Per experiment")
    parser.add_argument("--wait-extractor", type=int, default=1200, help="Seconds before giving up")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    name, checkpoint, defaults, port = EXPERIMENTS[args.experiment]
    ids = args.gpus or defaults
    if min(ids) < 0 or len(set(ids)) != len(ids) or len(ids) > 8:
        parser.error("Expected 1 to 8 distinct nonnegative GPU indices")
    if min(args.concurrency, args.extract_concurrency) < 1 or args.wait_extractor < 0:
        parser.error("Expected positive concurrency and a nonnegative extractor timeout")
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", AGENT_REQUIRE_IDLE="1")
    os.environ.setdefault("AGENT_GPU_WAIT_SECONDS", "60")
    out = args.output_dir = gold.OUTPUT / f"docscope_grpo_{name}_v5c_extract_v3"
    samples, paths, evidence, ref, manifest = gold.cohort()
    base = Path(manifest["extractor"]).resolve()
    original, base_id = gold.weights(base)
    trained, full_id = gold.weights(checkpoint)
    if gold.read(checkpoint / "trainer_state.json")["global_step"] != 211 or trained != gold.reasoner_shapes(original):
        raise ValueError(f"Incomplete or incompatible checkpoint: {checkpoint}")
    gpus = {"full": ids}
    manifest.update(models=dict(base=base_id, full=full_id), gpus=gpus, concurrency=args.concurrency,
                    remote_extractor=dict(url=remote.URL, model=remote.MODEL, concurrency=args.extract_concurrency),
                    launcher=gold.sha(__file__), pipeline=gold.sha(remote.__file__), runner=gold.sha(gold.__file__))
    owners = gold.direct.shard_assignments(samples, len(ids), "document")
    print(f"{name} {checkpoint} ({len(trained)} tensors) | {len(samples)} questions | output={out}")
    print(f"GPUs {ids} split {[owners.count(i) for i in range(len(ids))]} ports {port}..{port+len(ids)-1} "
          f"TP=1 concurrency={args.concurrency}/GPU | {remote.MODEL} {remote.URL} concurrency={args.extract_concurrency}")
    if args.dry_run:
        return
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock, gold.launcher.interrupt_handler():
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta = out / "run_config.json"
        if meta.exists() and gold.read(meta) != manifest:
            raise ValueError(f"Cannot resume with changed settings. Check {meta}")
        rows = gold.load_rows(out / "full", samples)
        jobs = gold.plan("reasoner", {"full": rows}, owners, gpus, port)
        waiting = [r for r in rows if r["status"] != "complete" and r.get("reasoner_outcome") in gold.READY]
        if jobs or waiting:
            wait_extractor(args.wait_extractor)
            gold.atomic(meta, manifest)
            with TemporaryDirectory(dir=out, prefix=".weights-") as tmp:
                view = gold.model_view(base, checkpoint, Path(tmp) / "full") if jobs else None
                remote.pipeline(args, jobs, waiting, paths, evidence, view)
        gold.report(out, {"full": rows}, ref)


if __name__ == "__main__":
    main()
