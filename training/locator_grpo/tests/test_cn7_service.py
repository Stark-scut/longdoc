"""Validate shared-index deployment locally, without launching SSH or a service."""

import shlex
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from agent.logging import atomic, fingerprint
from training.locator_grpo import cn7


class SharedColEmbedTest(unittest.TestCase):
    def test_require_complete_index_and_launch_only_server(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(cn7.data, "PACK", root / "pages"))
        self.enterContext(patch.object(cn7.launcher, "port_available", return_value=True))
        launch = self.enterContext(patch.object(cn7.os, "execvp"))
        plan = {
            "backend": "transformers",
            "format": "colembed-page-index-v1",
            "attn_implementation": "flash_attention_2",
            "documents": {"a": {"embedding_file": "a.safetensors", "pages": [{"page_index": 0}]}},
            "model": {"path": "/model", "embedding_dim": 2},
        }
        plan.update(index_id=fingerprint(plan), complete=False)
        index = root / "cn7/index" / plan["index_id"]
        args = SimpleNamespace(gpu=7, dry_run=False)
        for status in (False, True):
            atomic(index / "manifest.json", dict(plan, complete=status))
            with self.assertRaisesRegex(SystemExit, "index.sh --gpus 1 5 6 7"):
                cn7.colembed(args, plan)
        launch.assert_not_called()
        save_file(
            {"embeddings": torch.ones((1, 4, 2)), "page_indices": torch.arange(1)},
            index / "a.safetensors",
            metadata={"doc_id": "a", "index_id": plan["index_id"]},
        )
        cn7.colembed(args, plan)
        name, cmd = launch.call_args.args
        self.assertEqual(name, "ssh")
        self.assertIn("127.0.0.1:28406:127.0.0.1:18406", cmd)
        script = shlex.split(cmd[-1])[-1]
        self.assertIn("evaluations.agent.serve_colembed", script)
        self.assertIn(f"--index-dir {index}", script)
        self.assertIn("tee -a ", script)
        self.assertNotIn("rsync", script)
        self.assertNotIn("--batch", script)
