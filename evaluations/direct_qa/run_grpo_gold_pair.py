#!/usr/bin/env python3
"""Evaluate a DocScope GRPO pair or a standalone LoRA on the frozen v5c cohort."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

from safetensors import safe_open

from evidence_input import ROOT, EvidenceInput
from agent import launcher
from agent.logging import atomic, read, sha
import agent_reasoner_eval as ar
import evaluate_qwen35_mmlongbench as direct
from run_gold_agent_reasoner import official, OUTPUT

PAIR = ROOT / "output/docscope_grpo_pilot/comparisons/pair_20261215_114224_2432637"
REFERENCE = OUTPUT / "qwen35_gold_ocr_crops_agent_reasoner_v5c_extract_v3"
PROMPT = ROOT / "agent/prompts/reasoner_v5c.txt"
EXTRACT = ROOT / "agent/prompts/extract_v3.txt"
SERVE = Path(__file__).resolve().with_name("serve_qwen35_mmlongbench.sh")
NAME = "qwen35-mmlongbench"
MODES = ("lora", "full")
READY = {"answerable", "protocol_fallback"}


def weights(directory):
    index = directory / "model.safetensors.index.json"
    mapping = read(index)["weight_map"]
    shapes, files = {}, {}
    for name in sorted(set(mapping.values())):
        path = directory / name
        stat = path.stat()
        files[name] = [stat.st_size, stat.st_mtime_ns]
        with safe_open(path, framework="np") as handle:
            for key in handle.keys():
                if mapping.get(key) != name:
                    raise ValueError(f"Bad weight index for {key} in {directory}")
                shapes[key] = handle.get_slice(key).get_shape()
    if shapes.keys() != mapping.keys():
        raise ValueError(f"Missing tensors in {directory}")
    return shapes, dict(path=str(directory), index=sha(index), files=files)


def reasoner_shapes(base):
    # HF does not export the unused multi-token prediction head.
    return {k: v for k, v in base.items() if not k.startswith("mtp.")}


def checkpoints(base, lora, full=None):
    original, base_id = weights(base)
    trained = reasoner_shapes(original)
    models = dict(base=base_id)
    if full is not None:
        full_shapes, models["full"] = weights(full)
        if full_shapes != trained:
            raise ValueError("Full checkpoint differs from the base architecture")
        print(f"Validated {len(trained)} Full tensors")
    config = read(lora / "adapter_config.json")
    if Path(config["base_model_name_or_path"]).resolve() != base or config["peft_type"] != "LORA":
        raise ValueError("Wrong adapter or base model")
    adapter = lora / "adapter_model.safetensors"
    with safe_open(adapter, framework="np") as handle:
        tensors = {key: handle.get_slice(key).get_shape() for key in handle.keys()}
    pairs = [k.removesuffix(".lora_A.weight") for k in tensors if k.endswith(".lora_A.weight")]
    if not pairs or len(tensors) != 2 * len(pairs):
        raise ValueError("Expected paired LoRA weights")
    for key in pairs:
        out_dim, in_dim = trained[key.removeprefix("base_model.model.") + ".weight"]
        if (tensors[key + ".lora_A.weight"] != [config["r"], in_dim] or
                tensors[key + ".lora_B.weight"] != [out_dim, config["r"]]):
            raise ValueError(f"Invalid adapter shape for {key}")
    print(f"Validated {len(pairs)} LoRA pairs")
    models["lora"] = dict(path=str(lora), pairs=len(pairs),
                          config=sha(lora / "adapter_config.json"), weights=sha(adapter))
    return models


def merge_adapter(base, adapter, dest, pairs):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    torch.set_num_threads(8)
    model = AutoModelForImageTextToText.from_pretrained(
        base, dtype=torch.bfloat16, device_map={"": "cpu"}, local_files_only=True,
        attn_implementation="eager")
    tuned = PeftModel.from_pretrained(model, str(adapter), local_files_only=True)
    if sum(".lora_A." in k for k, _ in tuned.named_parameters()) != pairs:
        raise ValueError("PEFT did not load all LoRA modules")
    with torch.no_grad():
        merged = tuned.merge_and_unload(safe_merge=True)
        merged.save_pretrained(dest, max_shard_size="4GB")


def model_view(base, source, dest):
    # Use exactly the archived tokenizer, template, vision processor and generation defaults.
    dest.mkdir()
    for f in base.iterdir():
        if f.suffix in {".json", ".jinja", ".txt"} and f.name != "model.safetensors.index.json":
            (dest / f.name).symlink_to(f)
    index = source / "model.safetensors.index.json"
    for name in set(read(index)["weight_map"].values()) | {index.name}:
        (dest / name).symlink_to(source / name)
    return dest


def cohort():
    config = read(REFERENCE / "run_config.json")
    archived = read(REFERENCE / "comparison_inputs.json")
    source = Path(config["input"])
    samples = read(source)
    paths = direct.sample_page_sets(Path(config["images_dir"]), samples)
    evidence = EvidenceInput(paths, config["blocks"], config["crop_root"])
    protocol = ar.protocol(PROMPT, EXTRACT)
    if (len(samples) != 838 or sha(source) != archived["input_sha256"] or
            evidence.metadata != archived["evidence_content"] or
            any(protocol[k] != archived["protocol"][k] for k in ("reasoner_prompt", "candidate_first"))):
        raise ValueError("Evidence, questions or prompts differ from the archived v5c run")
    ref = sorted(read(REFERENCE / "merged.json"), key=lambda r: r["_sample_index"])
    for i, (sample, pages, old) in enumerate(zip(samples, paths, ref, strict=True)):
        if (i != old["_sample_index"] or any(old[k] != v for k, v in sample.items()) or
                old["generation_input"] != evidence.describe(pages) or
                old["status"] not in ("complete", "not_answered")):
            raise ValueError(f"Reference mismatch on sample {i}")
    manifest = dict(input=str(source), input_sha256=sha(source), evidence=evidence.metadata,
                    reference=str(REFERENCE), reference_sha256=sha(REFERENCE / "merged.json"),
                    archived_protocol=archived["protocol"], protocol=protocol,
                    evaluator=sha(ar.__file__), scorer=sha(direct.SCORER_PATH), server=sha(SERVE),
                    max_tokens=8192, extract_max_tokens=2048, seed=0, extractor=config["model_path"])
    return samples, paths, evidence, ref, manifest


def request_args(folder, port):
    url = f"http://127.0.0.1:{port}/v1"
    return argparse.Namespace(output=folder / "merged.json", base_url=url, model=NAME,
                              extractor_base_url=url, extractor_model=NAME, seed=0,
                              max_pixels=1048576, max_tokens=8192, extract_max_tokens=2048, timeout=600)


def result_path(folder, index):
    return folder / "samples" / f"{index:04d}.json"


def evaluate(row, args, config, evidence, paths, stage, prompts):
    extract = stage == "extract"
    if extract != (row.get("reasoner_outcome") in READY):
        raise ValueError("Refusing to send a request to the wrong model")
    path = result_path(args.output.parent, row["_sample_index"])
    row.pop("error", None)
    try:
        ar.evaluate(row, args, config, evidence, paths, lambda: atomic(path, row),
                    extract=extract, prompt=prompts[0], candidate_prompt=prompts[1])
    except Exception as exc:
        row.update(status="error", error=str(exc)[:2000])
        print(f"{path}: {exc}")
    atomic(path, row)


def start_server(folder, gpu, port, model, concurrency):
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GPU_IDS=str(gpu), TENSOR_PARALLEL_SIZE="1", PORT=str(port),
               MODEL_PATH=str(model), PYTHON_BIN=sys.executable, SERVER_LOGDIR=str(folder),
               DTYPE="bfloat16", MODEL_SEED="0", VLLM_GPU_MEMORY_UTILIZATION="0.95",
               MAX_MODEL_LEN="262144", MAX_NUM_SEQS=str(concurrency), MAX_NUM_BATCHED_TOKENS="4096",
               ENABLE_PREFIX_CACHING="1", ENFORCE_EAGER="1", MM_PROCESSOR_CACHE_GB="4",
               MAX_PIXELS="1048576", MIN_PIXELS="1024", MAX_PAGES="100", PROFILE_IMAGE_EDGE="1024",
               VLLM_USE_FLASHINFER_SAMPLER="0", VLLM_BATCH_INVARIANT="0", CPU_OFFLOAD_GB="0")
    for var in ("HF_OVERRIDES", "VLLM_ALLOW_LONG_MAX_MODEL_LEN", "DRY_RUN"):
        env.pop(var, None)
    with (folder / "startup.log").open("a") as log:
        return subprocess.Popen(["bash", str(SERVE)], env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)


def run_stage(stage, jobs, models, args, evidence, paths, prompts):
    servers, pools, futures = [], [], {}
    ports = [port for mode, gpu, port, indices in jobs]
    launcher.check_gpus([gpu for mode, gpu, port, indices in jobs])
    for port in ports:
        if not launcher.port_available(port):
            raise RuntimeError(f"Port {port} is busy. Choose another --port-base.")
    try:
        for mode, gpu, port, indices in jobs:
            folder = args.output_dir / mode / f"{stage}_gpu{gpu}"
            print(f"{stage} {mode} GPU={gpu} port={port} samples={len(indices)} logs={folder}")
            servers.append(start_server(folder, gpu, port, models[mode], args.concurrency))
        launcher.wait_ready(servers, ports, {"roles": {"locator": {"model": NAME}}}, 1200)
        for mode, gpu, port, rows in jobs:
            request = request_args(args.output_dir / mode, port)
            config = ar.configuration(request)
            pool = ThreadPoolExecutor(max_workers=args.concurrency)
            pools.append(pool)
            for row in rows:
                task = pool.submit(evaluate, row, request, config, evidence,
                                   paths[row["_sample_index"]], stage, prompts)
                futures[task] = row
        errors = 0
        for done, task in enumerate(as_completed(futures), 1):
            task.result()
            errors += futures[task]["status"] == "error"
            if done % 20 == 0 or done == len(futures):
                print(f"{stage} {done}/{len(futures)} errors={errors}")
            if any(server.poll() is not None for server in servers):
                raise RuntimeError(f"vLLM exited during {stage}, inspect {stage}_gpu*/server.log")
    finally:
        with launcher.cleanup_guard():
            for pool in pools:
                pool.shutdown(wait=False, cancel_futures=True)
            launcher.stop_groups(servers, signal.SIGTERM, 15)
            for pool in pools:
                pool.shutdown(wait=True)


def load_rows(folder, samples):
    rows = []
    for i, sample in enumerate(samples):
        path = result_path(folder, i)
        row = read(path) if path.exists() else dict(sample, _sample_index=i, status="pending")
        if row["_sample_index"] != i or any(row[k] != v for k, v in sample.items()):
            raise ValueError(f"Stale result: {path}")
        if row.get("reasoner_outcome") == "insufficient":
            row.update(status="not_answered", scoring_status="not_answered")
        rows.append(row)
    return rows


def plan(stage, results, owners, gpus, port_base):
    jobs = []
    for j, mode in enumerate(gpus):
        for shard, gpu in enumerate(gpus[mode]):
            rows = [row for row, owner in zip(results[mode], owners, strict=True)
                    if owner == shard and row["status"] not in {"complete", "not_answered"}
                    and (row.get("reasoner_outcome") in READY) == (stage == "extract")]
            if rows:
                port = port_base + 4 * (stage == "extract") + 2 * j + shard
                jobs.append((mode, gpu, port, rows))
    return jobs


def report(out, results, ref):
    comparison = {}
    for mode, rows in {"archived_base": ref, **results}.items():
        acc, f1 = official(rows)
        summary = dict(total=len(rows), complete=sum(r["status"] == "complete" for r in rows),
                       insufficient=sum(r["status"] == "not_answered" for r in rows),
                       errors=sum(r["status"] == "error" for r in rows),
                       acc_pct=100 * acc, f1_pct=100 * f1)
        if mode in MODES:
            merged = out / mode / "merged.json"
            atomic(merged, rows)
            direct.report(rows, merged)
            summary["delta_acc_pp"] = 100 * acc - comparison["archived_base"]["acc_pct"]
        comparison[mode] = summary
    atomic(out / "comparison.json", comparison)
    print(json.dumps(comparison, indent=2))
    if any(r["status"] not in {"complete", "not_answered"} for rows in results.values() for r in rows):
        raise RuntimeError("Incomplete results counted as zero. Inspect errors and rerun to resume.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lora-only", type=Path, metavar="CHECKPOINT",
                        help="Evaluate only this LoRA on one or two --lora-gpus")
    parser.add_argument("--lora-gpus", default="0,1")
    parser.add_argument("--full-gpus", default="2,3")
    parser.add_argument("--port-base", type=int, default=18600)
    parser.add_argument("--concurrency", type=int, default=48, help="per GPU")
    parser.add_argument("--pair-dir", type=Path, default=PAIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="check inputs on CPU without writing results")
    args = parser.parse_args()
    if args.lora_only and not args.output_dir:
        parser.error("Pass a separate --output-dir for --lora-only")
    modes = ("lora",) if args.lora_only else MODES
    gpus = {mode: list(map(int, getattr(args, mode + "_gpus").split(","))) for mode in modes}
    ids = [gpu for group in gpus.values() for gpu in group]
    shards = len(gpus["lora"])
    if len(set(ids)) != len(ids) or min(ids) < 0:
        parser.error("Choose distinct nonnegative GPU indices")
    if args.lora_only:
        if shards not in (1, 2):
            parser.error("Choose one or two GPUs for --lora-only")
    elif any(len(x) != 2 for x in gpus.values()):
        parser.error("Choose two GPUs per checkpoint, all four distinct")
    if args.concurrency < 1 or not 1024 <= args.port_base <= 65528:
        parser.error("Invalid concurrency or port range")
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", AGENT_REQUIRE_IDLE="1")
    os.environ.setdefault("AGENT_GPU_WAIT_SECONDS", "60")
    out = args.output_dir = (args.output_dir or OUTPUT / "docscope_grpo_211_v5c_extract_v3").resolve()
    samples, paths, evidence, ref, manifest = cohort()
    base = Path(manifest["extractor"]).resolve()
    if args.lora_only:
        lora, full = args.lora_only.resolve(), None
    else:
        lora, full = [args.pair_dir.resolve() / mode / "checkpoint-211" for mode in MODES]
    manifest["models"] = checkpoints(base, lora, full)
    manifest.update(gpus=gpus, concurrency=args.concurrency, launcher=sha(__file__))
    owners = direct.shard_assignments(samples, shards, "document")
    split = " + ".join(str(owners.count(i)) for i in range(shards))
    print(f"{len(samples)} questions per model, split {split}, "
          f"GPUs {gpus}, TP=1, concurrency={args.concurrency}/GPU")
    print(f"Reasoners: {', '.join(manifest['models'][m]['path'] for m in modes)}\nExtractor: {base}\nOutput: {out}")
    print(f"Archived v5c ACC={official(ref)[0]:.4%} (historical reference, not rerun)")
    if args.dry_run:
        return
    out.mkdir(parents=True, exist_ok=True)
    prompts = PROMPT.read_text(), EXTRACT.read_text()
    with (out / ".lock").open("a") as lock, launcher.interrupt_handler():
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta = out / "run_config.json"
        if meta.exists() and read(meta) != manifest:
            raise ValueError("Run configuration changed. Choose a new --output-dir.")
        atomic(meta, manifest)
        results = {mode: load_rows(out / mode, samples) for mode in modes}
        for stage in ("reasoner", "extract"):
            jobs = plan(stage, results, owners, gpus, args.port_base)
            if not jobs:
                continue
            models = dict.fromkeys(modes, base)
            with TemporaryDirectory(dir=out, prefix=".weights-") as tmp:
                folder = Path(tmp)
                if stage == "reasoner":
                    launcher.check_gpus([job[1] for job in jobs])
                    if any(job[0] == "lora" for job in jobs):
                        if shutil.disk_usage(out).free < 22 * 2**30:
                            raise OSError("Need 22 GiB free for transient LoRA merge and logs")
                        print("Merging LoRA on CPU (temporary BF16 weights)...")
                        merge_adapter(base, lora, folder / "weights", manifest["models"]["lora"]["pairs"])
                        if weights(folder / "weights")[0] != reasoner_shapes(weights(base)[0]):
                            raise ValueError("Merged LoRA architecture mismatch")
                        models["lora"] = model_view(base, folder / "weights", folder / "lora")
                    if full is not None:
                        models["full"] = model_view(base, full, folder / "full")
                run_stage(stage, jobs, models, args, evidence, paths, prompts)
        report(out, results, ref)


if __name__ == "__main__":
    main()
