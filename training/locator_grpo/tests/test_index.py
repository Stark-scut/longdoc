"""CPU simulation of cn5 index workers writing real DocScope page shards."""

import fcntl
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

from agent.logging import atomic, fingerprint, read, sha
from agent.retrieval import load_index
from training.locator_grpo import index


class IndexTest(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(TemporaryDirectory()))
        self.pack = base / "pages"
        self.gpus = [1, 5, 6, 7]
        docs = {}
        for n in range(1, 9):
            doc = f"doc{n}"
            (self.pack / doc).mkdir(parents=True)
            pages = []
            for i in range(n):
                name = f"{doc}/page_{i}.png"
                Image.new("RGB", (2, 2), (n, i, 0)).save(self.pack / name)
                pages.append({"image": name, "page_index": i, "sha256": sha(self.pack / name)})
            docs[doc] = {"pages": pages, "embedding_file": f"documents/{doc}.safetensors"}
        plan = {
            "format": "colembed-page-index-v1",
            "backend": "transformers",
            "attn_implementation": "sdpa",
            "model": {"path": str(base / "model"), "embedding_dim": 2},
            "documents": docs,
        }
        self.plan = dict(plan, index_id=fingerprint(plan), complete=False)
        atomic(self.pack / "plan.json", self.plan)
        self.root = base / "index" / self.plan["index_id"]
        self.root.mkdir(parents=True)
        self.args = (self.plan, self.pack, self.root, self.gpus)
        self.enterContext(patch.dict(os.environ))
        self.enterContext(patch.object(index.index_docscope, "verify_inputs"))
        self.check = self.enterContext(patch.object(index.launcher, "check_gpus"))
        self.stop = self.enterContext(patch.object(index.launcher, "stop_groups"))
        self.start = self.enterContext(patch.object(index.pair, "start", side_effect=self.fake_start))
        self.enterContext(patch("torch.cuda.empty_cache"))
        model = Mock()
        model.eval.return_value = model
        model.forward_images.side_effect = self.encode
        self.enterContext(patch("transformers.AutoModel.from_pretrained", return_value=model))
        self.failed_gpu = None
        self.loads = []

    def encode(self, images, batch_size):
        self.assertEqual(batch_size, 4)
        self.loads[-1] += len(images)
        return torch.tensor([[im.getpixel((0, 0))[:2]] for im in images], dtype=torch.float32)

    def fake_start(self, cmd, ids, log, **kwargs):
        self.assertEqual(len(ids), 1)
        self.assertFalse(read(self.root / "manifest.json")["complete"])
        self.loads.append(0)
        proc = Mock()
        if ids[0] == self.failed_gpu:
            proc.poll.return_value = 2
        else:
            index.worker(Path(cmd[-1]))
            proc.poll.return_value = 0
        return proc

    def test_four_workers_resume_and_repair(self):
        index.build(*self.args, batch=4)
        self.assertCountEqual([call.args[1][0] for call in self.start.call_args_list], self.gpus)
        self.assertEqual(self.loads, [9] * 4)
        manifest = load_index(self.root, backend="transformers")
        self.assertEqual(manifest, dict(self.plan, complete=True))
        for doc, entry in manifest["documents"].items():
            path = self.root / entry["embedding_file"]
            n = len(entry["pages"])
            with safe_open(path, framework="pt", device="cpu") as shard:
                self.assertEqual(shard.metadata(), {"index_id": self.plan["index_id"], "doc_id": doc})
                self.assertEqual(shard.get_tensor("page_indices").tolist(), list(range(n)))
                self.assertEqual(shard.get_tensor("embeddings").tolist(), [[[n, i]] for i in range(n)])
        self.start.reset_mock()
        self.check.reset_mock()
        index.build(*self.args, batch=4)
        self.start.assert_not_called()
        self.check.assert_not_called()
        broken = self.root / "documents/doc3.safetensors"
        broken.write_bytes(b"truncated shard")
        self.loads.clear()
        index.build(*self.args, batch=4)
        self.assertEqual(self.loads, [3])
        with safe_open(broken, framework="pt", device="cpu") as shard:
            self.assertEqual(shard.get_tensor("embeddings").shape, (3, 1, 2))
        # A valid header and the expected shape are insufficient if this is
        # another document's embedding file under the same full index ID.
        save_file(
            {"embeddings": torch.zeros(3, 1, 2), "page_indices": torch.arange(3)},
            broken,
            metadata={"index_id": self.plan["index_id"], "doc_id": "wrong"},
        )
        self.loads.clear()
        index.build(*self.args, batch=4)
        self.assertEqual(self.loads, [3])
        with safe_open(broken, framework="pt", device="cpu") as shard:
            self.assertEqual(shard.metadata()["doc_id"], "doc3")

    def test_interrupted_worker_does_not_publish(self):
        self.failed_gpu = 5
        with self.assertRaises(RuntimeError):
            index.build(*self.args, batch=4)
        self.stop.assert_called_once()
        self.assertFalse(read(self.root / "manifest.json")["complete"])
        self.failed_gpu = None
        index.build(*self.args, batch=4)
        self.assertEqual(sum(self.loads), 36)
        self.assertTrue(load_index(self.root, backend="transformers")["complete"])

    def test_success_exit_without_shards_does_not_publish(self):
        self.start.side_effect = None
        self.start.return_value.poll.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "Missing or invalid shards"):
            index.build(*self.args, batch=4)
        self.assertFalse(read(self.root / "manifest.json")["complete"])

    def test_lock_conflicts(self):
        path = self.root / ".lock"
        with path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaises(RuntimeError):
                index.build(*self.args, batch=4)
        # POSIX record locks conflict only across processes. A remote NFS
        # client may expose its flock as such a lock on the file server.
        program = (
            "import fcntl, sys\n"
            "with open(sys.argv[1], 'a') as lock:\n"
            "    fcntl.lockf(lock, fcntl.LOCK_EX)\n"
            "    print('locked', flush=True)\n"
            "    sys.stdin.readline()\n"
        )
        with subprocess.Popen(
            [sys.executable, "-B", "-c", program, str(path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as process:
            self.assertEqual(process.stdout.readline().strip(), "locked")
            with self.assertRaises(RuntimeError):
                index.build(*self.args, batch=4)
        self.start.assert_not_called()
