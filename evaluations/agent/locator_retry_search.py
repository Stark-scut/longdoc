"""Serve the frozen MMlongBench-Doc index with a local cache of first searches."""

import argparse
from pathlib import Path

from agent.documents import doc_key
from agent.logging import read
from agent.retrieval import load_index
from training.locator_grpo.rollout import retrieval

from .colembed_reference import NVIDIA_INDEX
from .encode_colembed_pages import model_identity

# Only the mount point changed since this index was built.
MODEL = Path("/media/data5/leizh/models/nemotron-colembed-vl-4b-v2")


def check(index_id, cases):
    manifest = load_index(NVIDIA_INDEX, backend="transformers")
    if manifest["index_id"] != index_id:
        raise ValueError("Expected the original MMlongBench-Doc index")
    identity = model_identity(MODEL)
    expected = dict(manifest["model"], path=str(MODEL))
    if any(identity[key] != value for key, value in expected.items()):
        raise ValueError(f"ColEmbed model differs from the original index: {MODEL}")
    rows = []
    for case in cases:
        doc = doc_key(case["doc_id"])
        shard = NVIDIA_INDEX / manifest["documents"][doc]["embedding_file"]
        if not shard.is_file():
            raise FileNotFoundError(shard)
        rows.append({"qid": str(case["_sample_index"]), "doc_id": doc, "question": case["question"]})
    return rows, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    plan = read(args.output / "plan.json")
    manifest = load_index(NVIDIA_INDEX, backend="transformers")
    if manifest["index_id"] != plan["index_id"]:
        raise ValueError("ColEmbed index changed")
    rows = plan["questions"]
    # Keep the original single-query NVIDIA encoding for both initial and dynamic searches.
    ranker = retrieval.TimedRanker(NVIDIA_INDEX, manifest, model_dir=MODEL, cache_bytes=12 * 2**30)
    settings = {"cache_gib": 12, "batch_size": 1, "wait_ms": 0}
    state = retrieval.prepare_initial(args.output, rows, ranker, settings)
    with retrieval.RolloutServer(("127.0.0.1", args.port), retrieval.RolloutHandler) as server:
        server.ranker = retrieval.QueuedSearch(ranker, rows, state)
        print(f"ColEmbed ready for {len(rows)} questions on port {args.port}", flush=True)
        try:
            server.serve_forever()
        finally:
            server.ranker.close()


if __name__ == "__main__":
    main()
