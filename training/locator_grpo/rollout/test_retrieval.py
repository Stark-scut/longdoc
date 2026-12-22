"""Offline ColEmbed tests. No network, GPU, model imports or real index required."""

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent.logging import atomic, read
from training.locator_grpo.rollout.retrieval import (
    QueuedSearch,
    prepare_initial,
    verify_initial,
)

SETTINGS = {"batch_size": 8, "wait_ms": 20, "cache_gib": 12}


class Ranker:
    def __init__(self):
        self.manifest = {
            "index_id": "local-index",
            "documents": {
                d: {"pages": [{"page_index": i} for i in range(n)]} for d, n in (("foo", 14), ("bar", 4))
            },
        }
        self.calls = []
        self.drift = False
        self.cache = {}
        self.cache_size = 0
        self.entered, self.release = threading.Event(), threading.Event()

    def rank(self, doc, queries, query_batch_size):
        self.calls.append((doc, queries, query_batch_size))
        if "broken" in queries:
            raise ValueError("rank failed")
        if "block" in queries:
            self.entered.set()
            if not self.release.wait(5):
                raise TimeoutError("test driver never released ranker")
        self.cache[doc] = True
        n = len(self.manifest["documents"][doc]["pages"])
        return [
            [((i + ord(q[0]) + int(self.drift and len(queries) > 1)) % n, 10.0 - i) for i in range(n)]
            for q in queries
        ]


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        self.ranker = Ranker()
        self.rows = [
            {"qid": str(i), "index": i, "question": q, "doc_id": doc}
            for i, (q, doc) in enumerate([("one", "foo"), ("two", "foo"), ("one", "bar")])
        ]
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)

    def prepare(self, **overrides):
        return prepare_initial(self.root, self.rows, self.ranker, SETTINGS | overrides)

    def test_precompute_and_resume(self):
        saved = self.prepare()
        self.assertEqual(
            {key: len(v) for key, v in saved["hits"].items()},
            {"0": 10, "1": 10, "2": 4},
        )
        self.assertEqual(saved["effective_batch_size"], 8)
        self.assertGreater(saved["checked_queries"], 0)
        self.ranker.calls.clear()
        self.assertEqual(saved, self.prepare())
        self.assertEqual(self.ranker.calls, [])
        with self.assertRaises(ValueError):
            self.prepare(batch_size=1)
        with self.assertRaises(ValueError):
            verify_initial(self.root, self.rows, self.ranker.manifest | {"index_id": "different"})
        self.rows[1]["question"] = "changed"
        with self.assertRaises(ValueError):
            self.prepare()

    def test_rejects_corruption(self):
        self.prepare()
        path = self.root / "initial.json"
        record = read(path)
        record["hits"]["0"][0]["score"] += 1
        atomic(path, record)
        with self.assertRaises(ValueError):
            verify_initial(self.root, self.rows, self.ranker.manifest)

    def test_resume_partial_after_interrupt(self):
        docs = self.ranker.manifest["documents"]
        self.rows = []
        for i in range(18):
            doc = f"a{i}"
            docs[doc] = docs["foo"]
            self.rows.append({"qid": doc, "index": i, "doc_id": doc, "question": "a"})
        first = self.ranker.rank

        def fail_at_17(doc, *args, **kwargs):
            if doc == "a16":
                raise RuntimeError("interrupted")
            return first(doc, *args, **kwargs)

        with (
            patch.object(self.ranker, "rank", fail_at_17),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            self.prepare()
        self.assertFalse((self.root / "initial.json").exists())
        self.ranker.calls.clear()
        self.assertEqual(len(self.prepare()["hits"]), 18)
        self.assertEqual([d for d, _, _ in self.ranker.calls], ["a16", "a17"])

    def test_batch_drift_falls_back_before_caching(self):
        self.ranker.drift = True
        saved = self.prepare()
        self.assertEqual(saved["effective_batch_size"], 1)
        self.assertEqual(saved["hits"]["0"][0]["page"], ord("o") % 14)

    def service(self, **overrides):
        saved = self.prepare()
        self.ranker.calls.clear()
        service = QueuedSearch(self.ranker, self.rows, saved, **overrides)
        self.addCleanup(service.close)
        return service

    @staticmethod
    def request(doc="foo", query="one", k=3):
        return {"doc_id": doc, "query": query, "top_k": k, "index_id": "local-index"}

    def test_cached_hits_never_touch_gpu_and_are_isolated(self):
        service = self.service()
        for doc in ("foo", "bar"):
            for _ in range(8):
                hits = service.search(self.request(doc))["hits"]
                self.assertEqual(len(hits), 3)
                self.assertEqual(hits[0]["page"], ord("o") % (14 if doc == "foo" else 4))
                hits[0]["page"] = -1
        self.assertFalse(self.ranker.calls)
        self.assertEqual(service.health()["metrics"]["initial_hits"], 16)
        self.assertEqual(len(service.search(self.request(k=12))["hits"]), 12)
        with self.assertRaises(ValueError):
            service.search(self.request() | {"index_id": "other"})
        with self.assertRaises(ValueError):
            service.search(self.request("bar", k=5))

    def test_dynamic_batching_and_single_flight(self):
        service = self.service()
        with ThreadPoolExecutor(5) as pool:
            self.addCleanup(self.ranker.release.set)
            head = pool.submit(service.search, self.request(query="block"))
            self.assertTrue(self.ranker.entered.wait(2))
            jobs = [
                pool.submit(service.search, self.request(*args))
                for args in [
                    ("foo", "x", 1),
                    ("bar", "y", 4),
                    ("foo", "z", 3),
                    ("foo", "x", 6),
                ]
            ]
            try:
                with service.cv:
                    self.assertTrue(
                        service.cv.wait_for(
                            lambda: service.health()["metrics"]["dynamic_requests"] == 5,
                            2,
                        )
                    )
                # A slow dynamic search must not block an already-cached first observation.
                self.assertTrue(service.search(self.request())["hits"])
            finally:
                self.ranker.release.set()
            head.result()
            results = [job.result()["hits"] for job in jobs]
        self.assertEqual([len(r) for r in results], [1, 4, 3, 6])
        self.assertEqual(
            [r[0]["page"] for r in results],
            [ord("x") % 14, ord("y") % 4, ord("z") % 14, ord("x") % 14],
        )
        self.assertEqual(len(self.ranker.calls), 3)
        self.assertTrue(any(d == "foo" and set(qs) == {"x", "z"} for d, qs, _ in self.ranker.calls))
        self.assertEqual(service.health()["metrics"]["dynamic_queries"], 4)

    def test_errors_do_not_kill_worker_or_poison_cache(self):
        service = self.service()
        with self.assertRaisesRegex(RuntimeError, "rank failed"):
            service.search(self.request(query="broken"))
        self.assertTrue(service.health()["ready"])
        self.assertTrue(service.search(self.request(query="x"))["hits"])
        self.assertEqual(service.health()["metrics"]["errors"], 1)

    def test_overloaded_queue_still_serves_first_searches(self):
        service = self.service(capacity=1)
        with ThreadPoolExecutor(1) as pool:
            head = pool.submit(service.search, self.request(query="block"))
            try:
                self.assertTrue(self.ranker.entered.wait(2))
                with self.assertRaisesRegex(RuntimeError, "queue full"):
                    service.search(self.request(query="another"))
                self.assertTrue(service.search(self.request())["hits"])
                self.assertEqual(service.health()["metrics"]["rejected"], 1)
            finally:
                self.ranker.release.set()
            head.result()

    def test_expired_requests_are_not_executed(self):
        service = self.service(timeout=0.25)
        try:
            with self.assertRaises(TimeoutError):
                service.search(self.request(query="block"))
            with self.assertRaises(TimeoutError):
                service.search(self.request(query="expired"))
        finally:
            self.ranker.release.set()
        self.assertTrue(service.search(self.request(query="other"))["hits"])
        self.assertNotIn("expired", [q for _, qs, _ in self.ranker.calls for q in qs])
        self.assertEqual(service.health()["metrics"]["timeouts"], 2)


if __name__ == "__main__":
    unittest.main()
