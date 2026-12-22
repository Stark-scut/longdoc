"""Evaluate P2 on archived gold OCR/crops, extracting in parallel on cn7."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import os
from pathlib import Path
import signal
from tempfile import TemporaryDirectory

import httpx
import run_grpo_gold_pair as gold

P2 = Path("/media/data4/leizh/docscope_grpo_pilot/p2_full_llm_20261216_221925_512382/checkpoint-211")
OUT = gold.OUTPUT / "docscope_grpo_p2_full_llm211_v5c_extract_v3"
URL = "http://127.0.0.1:28785/v1"
MODEL = "p2-extract-v3"


def check_extractor():
    with httpx.Client(timeout=10, trust_env=False) as client:
        response = client.get(URL + "/models")
        response.raise_for_status()
        item = next((m for m in response.json()["data"] if m["id"] == MODEL), None)
        if item is None or int(item.get("max_model_len") or 16384) < 16384:
            raise RuntimeError(f"Expected {MODEL} with 16384 token context at {URL}")


def pipeline(args, jobs, waiting, paths, evidence, model):
    prompts = gold.PROMPT.read_text(), gold.EXTRACT.read_text()
    folder = args.output_dir / "full"
    remote = gold.request_args(folder, 28785)
    remote.extractor_base_url, remote.extractor_model = URL, MODEL
    remote_config = gold.ar.configuration(remote)
    servers, pools, pending, scoring = [], [], {}, []
    ports = [port for _, _, port, _ in jobs]
    if jobs:
        gold.launcher.check_gpus([gpu for _, gpu, _, _ in jobs])
        if not all(gold.launcher.port_available(p) for p in ports):
            raise RuntimeError(f"Busy Reasoner port in {ports}")
    extractor = ThreadPoolExecutor(max_workers=args.extract_concurrency)
    def enqueue(row):
        scoring.append(extractor.submit(gold.evaluate, row, remote, remote_config, evidence,
                                        paths[row["_sample_index"]], "extract", prompts))
    try:
        for row in waiting:
            enqueue(row)
        try:
            for _, gpu, port, rows in jobs:
                log = folder / f"reasoner_gpu{gpu}"
                print(f"GPU {gpu} port {port} samples={len(rows)} logs={log}")
                servers.append(gold.start_server(log, gpu, port, model, args.concurrency))
            if servers:
                gold.launcher.wait_ready(servers, ports, {"roles": {"locator": {"model": gold.NAME}}}, 1800)
            for _, gpu, port, rows in jobs:
                request = gold.request_args(folder, port)
                config = gold.ar.configuration(request)
                pool = ThreadPoolExecutor(max_workers=args.concurrency)
                pools.append(pool)
                for row in rows:
                    pending[pool.submit(gold.evaluate, row, request, config, evidence,
                                        paths[row["_sample_index"]], "reasoner", prompts)] = row
            errors = 0
            for done, task in enumerate(as_completed(pending), 1):
                task.result()
                row = pending[task]
                if row["status"] == "error":
                    errors += 1
                elif row.get("reasoner_outcome") in gold.READY:
                    enqueue(row)
                if done % 20 == 0 or done == len(pending):
                    print(f"Reasoner {done}/{len(pending)} errors={errors} | "
                          f"Extract finished={sum(f.done() for f in scoring)}/{len(scoring)}")
                if any(s.poll() is not None for s in servers):
                    raise RuntimeError("Reasoner server exited. Inspect full/reasoner_gpu*/server.log")
        finally:
            with gold.launcher.cleanup_guard():
                for pool in pools:
                    pool.shutdown(wait=False, cancel_futures=True)
                if servers:
                    gold.launcher.stop_groups(servers, signal.SIGTERM, 15)
                for pool in pools:
                    pool.shutdown(wait=True)
        for done, task in enumerate(as_completed(scoring), 1):
            task.result()
            if done % 100 == 0 or done == len(scoring):
                print(f"Extract {done}/{len(scoring)}")
    finally:
        extractor.shutdown(wait=True, cancel_futures=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", type=int, nargs=4, default=[4, 5, 6, 7])
    p.add_argument("--concurrency", type=int, default=48, help="Per Reasoner GPU")
    p.add_argument("--extract-concurrency", type=int, default=8)
    p.add_argument("--output-dir", type=Path, default=OUT)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if min(args.gpus) < 0 or len(set(args.gpus)) != 4 or min(args.concurrency, args.extract_concurrency) < 1:
        p.error("Expected four distinct GPU indices and positive concurrency")
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", AGENT_REQUIRE_IDLE="1")
    os.environ.setdefault("AGENT_GPU_WAIT_SECONDS", "60")
    out = args.output_dir = args.output_dir.resolve()
    samples, paths, evidence, ref, manifest = gold.cohort()
    base = Path(manifest["extractor"]).resolve()
    original, base_id = gold.weights(base)
    trained, full_id = gold.weights(P2)
    if gold.read(P2 / "trainer_state.json")["global_step"] != 211 or trained != gold.reasoner_shapes(original):
        raise ValueError("P2 checkpoint incomplete or incompatible")
    gpus = {"full": args.gpus}
    manifest.update(models=dict(base=base_id, full=full_id), gpus=gpus, concurrency=args.concurrency,
                    remote_extractor=dict(url=URL, model=MODEL, concurrency=args.extract_concurrency),
                    launcher=gold.sha(__file__), runner=gold.sha(gold.__file__))
    owners = gold.direct.shard_assignments(samples, len(args.gpus), "document")
    print(f"Full-LLM {P2} ({len(trained)} tensors) | {len(samples)} questions | output={out}")
    print(f"GPUs {args.gpus} split {[owners.count(i) for i in range(len(args.gpus))]} "
          f"TP=1 concurrency={args.concurrency}/GPU | cn7 {MODEL} via {URL} concurrency={args.extract_concurrency}")
    if args.dry_run:
        return
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock, gold.launcher.interrupt_handler():
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta = out / "run_config.json"
        if meta.exists() and gold.read(meta) != manifest:
            raise ValueError("Run configuration changed. Choose a separate output directory.")
        gold.atomic(meta, manifest)
        rows = gold.load_rows(out / "full", samples)
        jobs = gold.plan("reasoner", {"full": rows}, owners, gpus, 18690)
        waiting = [r for r in rows if r["status"] != "complete" and r.get("reasoner_outcome") in gold.READY]
        if jobs or waiting:
            check_extractor()
            with TemporaryDirectory(dir=out, prefix=".weights-") as tmp:
                view = gold.model_view(base, P2, Path(tmp) / "full") if jobs else None
                pipeline(args, jobs, waiting, paths, evidence, view)
        gold.report(out, {"full": rows}, ref)


if __name__ == "__main__":
    main()
