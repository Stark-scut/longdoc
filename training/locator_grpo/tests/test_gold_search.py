"""Exercise Gold retrieval with CPU tensors, fake child processes and no network."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch
from PIL import Image

from agent.logging import atomic, read
from training.locator_grpo import gold_search as search


class GoldSearchTest(unittest.TestCase):
    def stub(self, owner, attr, **kwargs):
        return self.enterContext(patch.object(owner, attr, **kwargs))

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.rows = [
            {"doc_id": doc, "qid": q, "question": f"{q}?", "pages": [1], "answer": "private"}
            for doc, q in [("a", "q1"), ("a", "q2"), ("b", "q3")]
        ]
        docs = {
            doc: {"pages": [{"image": "page.png", "page_index": i} for i in range(n)]}
            for doc, n in [("a", 12), ("b", 15), ("unused", 18)]
        }
        self.plan = {"index_id": "full", "documents": docs, "model": {"path": ".", "embedding_dim": 2}}
        self.args = (self.root, self.rows, self.plan)
        self.check = self.stub(search.launcher, "check_gpus")
        self.stop = self.stub(search.launcher, "stop_groups")
        self.start = self.stub(search.pair, "start")
        self.health = self.stub(search.retrieval, "check_service")
        self.rank = self.stub(search.retrieval, "rank_pages")

    def test_service_partial_resume_and_offline_validation(self):
        ranking = [(p, float(10 - p)) for p in range(10)]
        url = "http://example.invalid:18406"
        self.rank.side_effect = [ranking, ranking, RuntimeError("service down"), ranking]
        with self.assertRaisesRegex(RuntimeError, "service down"):
            search.top10(*self.args, [], url=url)
        self.health.assert_called_once_with({"url": url, "index_id": "full"})
        self.assertEqual(self.rank.call_args_list[0].args[1:], ("a", "q1?", 10, range(12)))
        with self.assertRaises(FileNotFoundError):
            search.read_top10(*self.args)
        got = search.top10(*self.args, [], url=url)
        self.assertEqual(self.rank.call_count, 4)
        self.assertEqual(got, {q: list(range(10)) for q in ("q1", "q2", "q3")})
        self.assertEqual(search.read_top10(*self.args), got)
        self.assertEqual(search.top10(*self.args, [0, 1]), got)
        self.health.assert_called_with({"url": url, "index_id": "full"})
        self.assertEqual(self.health.call_count, 2)
        self.check.assert_not_called()
        self.start.assert_not_called()
        with self.assertRaises(ValueError):
            search.read_top10(self.root, self.rows, dict(self.plan, index_id="other"))
        path = self.root / "top10/a.json"
        cache = read(path)
        for invalid in [True, 1, -1, 12]:
            cache["hits"]["q1"][0] = invalid
            atomic(path, cache)
            with self.assertRaises(ValueError):
                search.read_top10(*self.args)

    def test_local_shards_reference_ranking_and_no_disk_vectors(self):
        Image.new("RGB", (2, 2)).save(self.root / "page.png")
        self.stub(search.data, "PACK", new=self.root)
        self.stub(search.index_docscope, "plan_for", return_value=self.plan)
        verify = self.stub(search.index_docscope, "verify_inputs")
        model = Mock()
        model.forward_images.side_effect = lambda images, **kw: torch.ones(len(images), 1, 2).bfloat16()
        model.forward_queries.side_effect = lambda queries, **kw: torch.ones(len(queries), 1, 2).bfloat16()

        def scores(queries, vectors, batch_size):
            self.assertEqual((queries.dtype, vectors.dtype, batch_size), (torch.float32, torch.float32, 16))
            # Highest score last, break remaining ties by physical page number.
            result = torch.zeros(len(queries), len(vectors))
            result[:, -1] = 1
            return result

        def init(ranker, index_dir, manifest):
            ranker.manifest, ranker.model = manifest, model

        def start(cmd, ids, log, **kw):
            self.assertEqual(cmd[: len(search.pair.PY) + 1], search.pair.PY + [search.__name__])
            self.assertNotIn("private", Path(cmd[-1]).read_text())
            search._worker(Path(cmd[-2]), Path(cmd[-1]))
            proc = Mock()
            proc.poll.return_value = 0
            return proc

        self.stub(search.NvidiaColEmbed, "__init__", new=init)
        self.start.side_effect = start
        model.get_scores.side_effect = scores
        self.check.side_effect = lambda ids: self.assertEqual(os.environ["AGENT_REQUIRE_IDLE"], "1")
        got = search.top10(*self.args, [2, 3])
        self.assertEqual([c.args[1] for c in self.start.call_args_list], [[2], [3]])
        self.assertEqual(verify.call_count, 2)
        self.assertEqual(model.forward_images.call_count, 2)
        self.assertEqual(got["q1"], [11, *range(9)])
        self.assertEqual(got["q2"], got["q1"])
        self.assertEqual(got["q3"], [14, *range(9)])
        self.assertFalse(list(self.root.rglob("*.safetensors")))
        self.health.assert_not_called()
        self.rank.assert_not_called()

    def test_worker_failure_stops_owned_groups(self):
        for ids in ([0, 0], [0], [-1, 1]):
            with self.assertRaises(ValueError):
                search.top10(*self.args, ids)
        self.start.assert_not_called()
        procs = [Mock(), Mock()]
        procs[0].poll.return_value = None
        procs[1].poll.return_value = 2
        self.start.side_effect = procs
        with self.assertRaisesRegex(RuntimeError, "ColEmbed"):
            search.top10(*self.args, [0, 1])
        self.stop.assert_called_once()
        self.assertEqual(self.stop.call_args.args[0], procs)
