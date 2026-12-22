"""First ColEmbed search for each Gold-qualified question, cached by PDF."""

import os
import signal
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

from agent import launcher, retrieval
from agent.documents import doc_key
from agent.logging import atomic, fingerprint, read
from evaluations.agent.colembed_reference import NvidiaColEmbed
from evaluations.agent.encode_colembed_pages import assign_documents
from training.docscope_grpo import hybrid_pair as pair
from training.docscope_grpo import index_docscope

from . import data


class _OnlineColEmbed(NvidiaColEmbed):
    """Keep the Agent's BF16 model, FP32 MaxSim and tie-breaking, replacing only shard I/O."""

    def page_vectors(self, doc):
        import torch
        from PIL import Image

        pages = self.manifest["documents"][doc]["pages"]
        with ExitStack() as stack, torch.inference_mode():
            images = [stack.enter_context(Image.open(data.PACK / p["image"])) for p in pages]
            vectors = self.model.forward_images(images, batch_size=4).float()
        if (
            vectors.ndim != 3
            or vectors.shape[0] != len(pages)
            or not vectors.shape[1]
            or vectors.shape[2] != self.manifest["model"]["embedding_dim"]
            or not torch.isfinite(vectors).all()
        ):
            raise ValueError(f"Invalid ColEmbed page vectors for {doc}")
        return [p["page_index"] for p in pages], vectors


def _record(plan, doc, queries, hits):
    size = len(plan["documents"][doc]["pages"])
    if not isinstance(hits, dict) or hits.keys() != queries.keys():
        raise ValueError(f"Incomplete ColEmbed rankings for {doc}")
    for qid, pages in hits.items():
        if (
            not isinstance(pages, list)
            or len(pages) != 10
            or any(type(p) is not int or not 0 <= p < size for p in pages)
            or len(set(pages)) != 10
        ):
            raise ValueError(f"Invalid ColEmbed top-10 for {qid}")
    return {"index_id": plan["index_id"], "doc_id": doc, "sha": fingerprint([queries, hits]), "hits": hits}


def _load(root, rows, plan, *, resume=False):
    groups, hits, pending = {}, {}, {}
    seen = set()
    for row in rows:
        doc, qid, q = row["doc_id"], row["qid"], row["question"]
        if doc_key(doc) != doc or doc not in plan["documents"] or qid in seen or not q.strip():
            raise ValueError(f"Invalid ColEmbed question {qid}")
        groups.setdefault(doc, {})[qid] = q
        seen.add(qid)
    for doc, queries in groups.items():
        path = root / "top10" / f"{doc}.json"
        if resume and not path.exists():
            pending[doc] = queries
            continue
        saved = read(path)
        if not isinstance(saved, dict) or saved != _record(plan, doc, queries, saved.get("hits")):
            raise ValueError(f"Stale ColEmbed cache for {doc}")
        hits.update(saved["hits"])
    return hits, pending


def read_top10(root, rows, plan):
    """Require a complete, matching cache. Never start a worker or contact a service."""
    return _load(root, rows, plan)[0]


def _worker(root, job):
    task = read(job)
    plan = index_docscope.plan_for(data.PACK)
    if task["index_id"] != plan["index_id"]:
        raise ValueError("ColEmbed plan changed before worker startup")
    groups = task["groups"]
    subset = {doc: plan["documents"][doc] for doc in groups}
    index_docscope.verify_inputs(data.PACK, dict(plan, documents=subset), Path(plan["model"]["path"]))
    ranker = _OnlineColEmbed(None, plan)
    for i, (doc, queries) in enumerate(groups.items(), 1):
        rankings = ranker.rank(doc, list(queries.values()), query_batch_size=1)
        hits = {qid: [p for p, _ in ranks[:10]] for qid, ranks in zip(queries, rankings, strict=True)}
        atomic(root / "top10" / f"{doc}.json", _record(plan, doc, queries, hits))
        print(f"ColEmbed {i}/{len(groups)} {doc} ({len(hits)} questions)", flush=True)


def _local(root, groups, plan, gpu_ids):
    if len(gpu_ids) != 2 or any(type(i) is not int or i < 0 for i in gpu_ids) or gpu_ids[0] == gpu_ids[1]:
        raise ValueError("Local ColEmbed expects two distinct nonnegative GPU IDs")
    shards, loads = assign_documents({d: plan["documents"][d] for d in groups}, gpu_ids)
    previous = os.environ.get("AGENT_REQUIRE_IDLE")
    os.environ["AGENT_REQUIRE_IDLE"] = "1"
    try:
        launcher.check_gpus(gpu_ids)
    finally:
        if previous is None:
            del os.environ["AGENT_REQUIRE_IDLE"]
        else:
            os.environ["AGENT_REQUIRE_IDLE"] = previous
    logs = root / "search" / uuid4().hex
    print(f"ColEmbed {len(groups)} PDFs, pages per GPU {loads}", flush=True)
    workers = []
    with launcher.interrupt_handler():
        try:
            for gpu, docs in shards.items():
                if not docs:
                    continue
                job = logs / f"gpu{gpu}.json"
                atomic(job, {"index_id": plan["index_id"], "groups": {d: groups[d] for d in docs}})
                cmd = pair.PY + ["training.locator_grpo.gold_search", str(root), str(job)]
                workers.append(pair.start(cmd, [gpu], job.with_suffix(".log"), TRANSFORMERS_OFFLINE="1"))
            while True:
                codes = [proc.poll() for proc in workers]
                if any(codes):
                    raise RuntimeError(f"ColEmbed worker failed {codes}. Inspect {logs}")
                if None not in codes:
                    return
                time.sleep(1)
        except BaseException:
            with launcher.cleanup_guard():
                launcher.stop_groups(workers, signal.SIGTERM, 20)
            raise


def top10(root, rows, plan, gpu_ids, url=None):
    """Use the full DocScope service if supplied, else encode each pending PDF once across two GPUs."""
    cached, pending = _load(root, rows, plan, resume=True)
    if not pending:
        return cached
    if url is None:
        _local(root.resolve(), pending, plan, gpu_ids)
    else:
        cfg = {"url": url.rstrip("/"), "index_id": plan["index_id"]}
        retrieval.check_service(cfg)
        for doc, queries in pending.items():
            valid = range(len(plan["documents"][doc]["pages"]))
            hits = {
                qid: [p for p, _ in retrieval.rank_pages(cfg, doc, query, 10, valid)]
                for qid, query in queries.items()
            }
            atomic(root / "top10" / f"{doc}.json", _record(plan, doc, queries, hits))
    return read_top10(root, rows, plan)


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), Path(sys.argv[2]))
