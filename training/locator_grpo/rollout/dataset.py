"""Full, label-free DocScope inputs and the immutable generation contract."""

from importlib.metadata import version
from pathlib import Path

from safetensors import safe_open

from agent.logging import atomic, fingerprint, read, sha
from agent.retrieval import load_index
from training.docscope_grpo.prepare import DATA
from training.locator_grpo import data

INDEX = "32171988c478ed74049cff90c1750f242a7a8f483020ca3655ec7565708101e4"
DEFAULT_OUTPUT = data.OUT / "docscope_base_x8"


def load():
    plan = data.index_docscope.plan_for(data.PACK)
    index = data.PACK.parent / "cn7" / "index" / INDEX
    manifest = load_index(index, backend="transformers")
    if manifest["index_id"] != INDEX or plan["index_id"] != INDEX:
        raise ValueError("Expected the complete DocScope page pack and matching index")
    rows = []
    for i, raw in enumerate(read(data.D / "benchmark.json")):
        rows.append(
            {
                "index": i,
                "qid": raw["id"],
                "doc_id": raw["pdf"]["doc_id_str"],
                "question": raw["question"],
            }
        )
    docs = manifest["documents"]
    if (
        len(rows) != 1124
        or len({r["qid"] for r in rows}) != len(rows)
        or {r["doc_id"] for r in rows} != set(docs)
        or any(not r["question"].strip() for r in rows)
        or sum(len(d["pages"]) for d in docs.values()) != 14014
    ):
        raise ValueError("Expected 1,124 distinct DocScope questions and 14,014 pages")
    # Only inspect headers and small page ID tensors, without reading the full
    # embedding bank or importing a GPU runtime in the supervisor.
    for doc, entry in docs.items():
        path = index / entry["embedding_file"]
        with safe_open(path, framework="numpy") as shard:
            meta = shard.metadata() or {}
            dims = shard.get_slice("embeddings").get_shape()
            if (
                meta.get("index_id") != INDEX
                or meta.get("doc_id") != doc
                or len(dims) != 3
                or dims[0] != len(entry["pages"])
                or dims[1] <= 0
                or dims[2] != manifest["model"]["embedding_dim"]
                or shard.get_tensor("page_indices").tolist() != [p["page_index"] for p in entry["pages"]]
            ):
                raise ValueError(f"Invalid ColEmbed shard {path}")
    return rows, manifest, index


def file_set(root, names):
    return {n: [(root / n).stat().st_size, (root / n).stat().st_mtime_ns] for n in sorted(names)}


def identity(args, rows, manifest):
    from . import worker

    # Endpoints and parallelism are replaceable on resume. Prompts, sampling,
    # data, model and index identity must not change between accepted samples.
    cfg = worker.config(1, 2, manifest["index_id"])
    for role in cfg["roles"].values():
        role.pop("url")
    cfg["colembed"].pop("url")
    base = data.BASE
    meta = [
        "model.safetensors.index.json",
        "config.json",
        "chat_template.jinja",
        "tokenizer_config.json",
        "tokenizer.json",
        "preprocessor_config.json",
    ]
    model = Path(manifest["model"]["path"])
    names = set(read(base / meta[0])["weight_map"].values())
    if not names or Path(cfg["model_path"]) != base:
        raise ValueError("Missing Qwen3.5-9B base model")
    root = data.R
    files = [
        "agent/" + f + ".py"
        for f in (
            "client",
            "config",
            "documents",
            "loop",
            "evidence",
            "reasoner",
            "reasoner_json_recovery",
            "retrieval",
            "status",
            "tools",
        )
    ]
    files += [
        "agent/prompts/locator_v2.txt",
        "agent/prompts/reasoner_v5c.txt",
        "training/locator_grpo/data.py",
        "training/docscope_grpo/prepare_quantity.py",
        "evaluations/agent/colembed_reference.py",
        "evaluations/agent/serve_colembed.py",
        "training/locator_grpo/rollout/worker.py",
        "training/locator_grpo/rollout/retrieval.py",
    ]
    return {
        "schema": "docscope-native-rollout-v1",
        "rollouts": args.rollouts,
        "index_id": manifest["index_id"],
        "questions": fingerprint(rows),
        "total": len(rows) * args.rollouts,
        "config": cfg,
        "retrieval": {
            "batch_size": args.batch_size,
            "wait_ms": args.wait_ms,
            "cache_gib": args.cache_gib,
        },
        "packages": {n: version(n) for n in ("vllm", "transformers", "torch")},
        "ocr": sha(data.D / "stage2_blocks_cache.jsonl"),
        "inventory": fingerprint(
            {doc: sha(DATA / "inventory" / (doc + ".json")) for doc in manifest["documents"]}
        ),
        "qwen_metadata": {n: sha(base / n) for n in meta},
        "qwen_weights": file_set(base, names),
        "colembed_weights": file_set(model, manifest["weights_sha256"]),
        "generation_files": {n: sha(root / n) for n in files},
    }


def prepare(output, rows, contract):
    path = output / "manifest.json"
    if path.exists():
        prior = read(path)
        if prior != contract:
            changed = [k for k in set(prior) | set(contract) if prior.get(k) != contract.get(k)]
            raise ValueError(f"Refusing to mix runs ({sorted(changed)} changed). Use a fresh --output.")
    else:
        allowed = {".lock", "launcher.log", "supervisor.pid", "run_status.json"}
        if any(p.name not in allowed for p in output.iterdir()):
            raise ValueError(f"Unrecognized nonempty output directory: {output}")
        atomic(path, contract)
    questions = output / "questions.jsonl"
    if not questions.exists():
        data.jsonl(questions, rows)
    if list(data.lines(questions)) != rows:
        raise ValueError("Questions file does not match the original benchmark")
