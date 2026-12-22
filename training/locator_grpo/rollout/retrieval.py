"""DocScope first-search cache and a single GPU consumer for native Agent /search requests."""

import argparse
import json
import math
import os
from collections import Counter, defaultdict, deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from threading import Condition, Thread
from time import monotonic

from agent.logging import atomic, fingerprint, read
from agent.retrieval import load_index
from evaluations.agent.colembed_reference import NvidiaColEmbed
from evaluations.agent.serve_colembed import (
    ColEmbedServer,
    Handler,
    search_input,
    search_result,
)


def _identity(rows, manifest):
    return {
        "schema": "docscope-initial-v1",
        "questions_hash": fingerprint(rows),
        "index_id": manifest["index_id"],
        "top_k": 10,
    }


def _check(record, rows, manifest, *, partial=False):
    digest = fingerprint({k: v for k, v in record.items() if k != "sha"})
    mismatch = any(record.get(k) != v for k, v in _identity(rows, manifest).items())
    if mismatch or digest != record.get("sha"):
        raise ValueError("ColEmbed initial cache fingerprint mismatch")
    hits = record["hits"]
    by_id = {r["qid"]: r for r in rows}
    if (
        len(by_id) != len(rows)
        or not hits.keys() <= by_id.keys()
        or (not partial and hits.keys() != by_id.keys())
    ):
        raise ValueError("ColEmbed initial cache has missing or duplicate questions")
    for qid, ranking in hits.items():
        pages = {p["page_index"] for p in manifest["documents"][by_id[qid]["doc_id"]]["pages"]}
        if (
            len(ranking) != min(10, len(pages))
            or len({h["page"] for h in ranking}) != len(ranking)
            or any(
                type(h["page"]) is not int
                or h["page"] not in pages
                or type(h["score"]) not in (float, int)
                or not math.isfinite(h["score"])
                for h in ranking
            )
            or ranking != sorted(ranking, key=lambda h: (-h["score"], h["page"]))
        ):
            raise ValueError(f"Invalid initial ranking for {qid}")
    return record


def verify_initial(output: Path, rows: list[dict], manifest: dict):
    """Validate all cached hits and their binding to the exact input list and index on CPU."""
    return _check(read(output / "initial.json"), rows, manifest)


def _probe(ranker, groups, size):
    """Use the same five decimal places that Document.search_hits exposes to the policy."""
    if size == 1:
        return 1, 0

    def observed(ranks):
        return [(p, round(s, 5)) for p, s in ranks[:10]]

    checked = 0
    for doc, group in groups.items():
        if len(group) < 2:
            continue
        queries = [r["question"] for r in group[:size]]
        reference = [observed(ranker.rank(doc, [q], query_batch_size=1)[0]) for q in queries]
        checked += len(queries)
        try:
            trial = ranker.rank(doc, queries, query_batch_size=len(queries))
        except (ValueError, RuntimeError) as exc:
            print(f"ColEmbed batch probe failed on {doc}, using single queries: {exc}", flush=True)
            return 1, checked
        if reference != [observed(hits) for hits in trial]:
            print(
                f"ColEmbed batch differs from single-query Top-10 on {doc}, using single queries",
                flush=True,
            )
            return 1, checked
        if checked >= 32:
            break
    return (size if checked else 1), checked


def prepare_initial(output, rows, ranker, settings):
    """Checkpoint whole PDFs. Interrupted startup can resume before the first Agent request."""
    manifest = ranker.manifest
    path = output / "initial.json"
    partial = output / "initial.partial.json"
    groups = defaultdict(list)
    for row in rows:
        groups[row["doc_id"]].append(row)
    if path.exists() or partial.exists():
        state = _check(
            read(path if path.exists() else partial),
            rows,
            manifest,
            partial=not path.exists(),
        )
        if state["settings"] != settings:
            raise ValueError("ColEmbed settings changed, use a fresh output directory")
        if path.exists():
            return state
        del state["sha"]
    else:
        size, n = _probe(ranker, groups, settings["batch_size"])
        state = {
            **_identity(rows, manifest),
            "settings": settings,
            "effective_batch_size": size,
            "checked_queries": n,
            "hits": {},
        }
    hits = state["hits"]
    size = state["effective_batch_size"]
    for i, (doc, group) in enumerate(groups.items(), 1):
        pending = [r for r in group if r["qid"] not in hits]
        for start in range(0, len(pending), size):
            batch = pending[start : start + size]
            ranks = ranker.rank(doc, [row["question"] for row in batch], query_batch_size=len(batch))
            for row, ranked in zip(batch, ranks, strict=True):
                hits[row["qid"]] = search_result(manifest["index_id"], ranked, 10)["hits"]
        if pending and i % 16 == 0:
            atomic(partial, dict(state, sha=fingerprint(state)))
            print(
                f"ColEmbed initial searches {len(hits)}/{len(rows)}, PDF {i}/{len(groups)}",
                flush=True,
            )
    state["sha"] = fingerprint(state)
    _check(state, rows, manifest)
    atomic(path, state)
    partial.unlink(missing_ok=True)
    return state


@dataclass
class Pending:
    queued: float = field(default_factory=monotonic)
    result: Future = field(default_factory=Future)
    waiters: int = 0


class TimedRanker(NvidiaColEmbed):
    """Measure page lookup time separately without changing encoding or MaxSim."""

    lookup_seconds = 0.0

    def page_vectors(self, doc):
        start = monotonic()
        pages = super().page_vectors(doc)
        self.lookup_seconds = monotonic() - start
        return pages


def _p95(values):
    return round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 4) if values else 0.0


class QueuedSearch:
    """Bound unique outstanding requests. Oldest PDF first, then coalesce its queries."""

    def __init__(self, ranker, rows, state, *, timeout=110, capacity=384):
        self.ranker = ranker
        self.index_id = ranker.manifest["index_id"]
        self.size = state["effective_batch_size"]
        self.wait = state["settings"]["wait_ms"] / 1000
        self.timeout = timeout  # The native client gives up after 120 s.
        self.capacity = capacity
        self.initial = {
            (row["doc_id"], row["question"]): tuple((h["page"], h["score"]) for h in state["hits"][row["qid"]])
            for row in rows
        }
        self.cv = Condition()
        self.pending = {}
        self.active = {}
        self.counters = Counter(
            dict.fromkeys(
                (
                    "initial_hits",
                    "dynamic_requests",
                    "dynamic_queries",
                    "batches",
                    "cache_hits",
                    "cache_misses",
                    "coalesced",
                    "errors",
                    "timeouts",
                    "rejected",
                ),
                0,
            )
        )
        self.latencies = deque(maxlen=512)
        self.queued = deque(maxlen=512)
        self.durations = deque(maxlen=512)
        self.lookups = deque(maxlen=512)
        self.closed = False
        self.worker = Thread(target=self._consume, name="colembed", daemon=True)
        self.worker.start()

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        self.worker.join(timeout=5)

    def health(self):
        with self.cv:
            metrics = dict(
                self.counters,
                queue_depth=len(self.pending),
                inflight=len(self.active),
                initial_questions=len(self.initial),
                batch_size=self.size,
                cache_bytes=self.ranker.cache_size,
                lookup_p95_seconds=_p95(self.lookups),
                p95_seconds=_p95(self.latencies),
                queue_p95_seconds=_p95(self.queued),
                batch_p95_seconds=_p95(self.durations),
            )
            return {
                "index_id": self.index_id,
                "ready": not self.closed and self.worker.is_alive(),
                "metrics": metrics,
            }

    def search(self, request):
        doc, query, k = search_input(request, self.ranker.manifest)
        key = doc, query
        started = monotonic()
        with self.cv:
            if self.closed or not self.worker.is_alive():
                raise RuntimeError("ColEmbed consumer stopped")
            cached = self.initial.get(key)
            if cached is not None and k <= len(cached):
                self.counters["initial_hits"] += 1
                return search_result(self.index_id, cached, k)
            self.counters["dynamic_requests"] += 1
            item = self.active.get(key) or self.pending.get(key)
            if item is None:
                if len(self.pending) + len(self.active) >= self.capacity:
                    self.counters["rejected"] += 1
                    raise RuntimeError("ColEmbed queue full")
                item = self.pending[key] = Pending()
            else:
                self.counters["coalesced"] += 1
            item.waiters += 1
            self.cv.notify_all()
        try:
            ranked = item.result.result(timeout=self.timeout)
            return search_result(self.index_id, ranked, k)
        except TimeoutError:
            with self.cv:
                self.counters["timeouts"] += 1
            raise TimeoutError("ColEmbed queue or execution timed out") from None
        finally:
            with self.cv:
                self.latencies.append(monotonic() - started)
                item.waiters -= 1
                if not item.waiters and self.pending.get(key) is item:
                    del self.pending[key]
                    self.cv.notify_all()

    def _take(self):
        with self.cv:
            while not self.closed:
                if not self.pending:
                    self.cv.wait()
                    continue
                first = next(iter(self.pending))
                keys = [key for key in self.pending if key[0] == first[0]][: self.size]
                remaining = self.pending[first].queued + self.wait - monotonic()
                if len(keys) < self.size and remaining > 0:
                    self.cv.wait(remaining)
                    continue
                self.active = {key: self.pending.pop(key) for key in keys}
                self.queued.extend(monotonic() - item.queued for item in self.active.values())
                self.counters["batches"] += 1
                self.counters["dynamic_queries"] += len(keys)
                self.counters["cache_hits" if first[0] in self.ranker.cache else "cache_misses"] += 1
                return first[0], [q for _, q in keys]
            return None

    def _consume(self):
        while (batch := self._take()) is not None:
            doc, queries = batch
            start = monotonic()
            try:
                ranks = self.ranker.rank(doc, queries, query_batch_size=len(queries))
                if len(ranks) != len(queries):
                    raise ValueError("Incomplete ColEmbed batch")
            except Exception as exc:  # noqa: BLE001 - forward each backend error to all waiters
                with self.cv:
                    self.counters["errors"] += len(queries)
                    for item in self.active.values():
                        item.result.set_exception(RuntimeError(f"ColEmbed failure for {doc}: {exc}"))
            else:
                with self.cv:
                    self.lookups.append(getattr(self.ranker, "lookup_seconds", 0.0))
                for item, ranking in zip(self.active.values(), ranks, strict=True):
                    item.result.set_result(ranking)
            finally:
                with self.cv:
                    self.durations.append(monotonic() - start)
                    self.active = {}


class RolloutHandler(Handler):
    def do_GET(self):
        if self.path == "/health":
            self.respond(200, self.server.ranker.health())
        else:
            super().do_GET()


class RolloutServer(ColEmbedServer):
    request_queue_size = 512


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--cache-gib", type=float, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--wait-ms", type=int, default=20)
    args = parser.parse_args()
    if not (0 <= args.cache_gib < math.inf and 1 <= args.batch_size <= 32 and 0 <= args.wait_ms <= 1000):
        parser.error("Invalid ColEmbed cache, batch size or wait time")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with (args.output / "questions.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    manifest = load_index(args.index_dir, backend="transformers")
    settings = {
        "cache_gib": args.cache_gib,
        "batch_size": args.batch_size,
        "wait_ms": args.wait_ms,
    }
    ranker = TimedRanker(args.index_dir, manifest, cache_bytes=int(args.cache_gib * 2**30))
    state = prepare_initial(args.output, rows, ranker, settings)
    with RolloutServer(("127.0.0.1", args.port), RolloutHandler) as server:
        server.ranker = QueuedSearch(ranker, rows, state)
        print(
            f"ColEmbed serving {len(rows)} questions, effective batch {server.ranker.size}",
            flush=True,
        )
        try:
            server.serve_forever()
        finally:
            server.ranker.close()


if __name__ == "__main__":
    main()
