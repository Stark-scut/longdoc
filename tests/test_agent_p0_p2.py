"""Offline tests for the split C8192 run and numeric Full-LLM pilot."""
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent import cli, launcher
from agent.logging import read
from training.docscope_grpo import train
from test_agent import Base


class SplitC(Base):
    def test_roles_share_one_document_queue(self):
        root = self.root / "run"
        args = cli.parser().parse_args(["eval", "--gpu-ids", "6", "--ports", "18406",
                                       "--output-dir", str(root)])
        ckpt = self.root / "checkpoint-211"
        ckpt.mkdir()
        (ckpt / "config.json").write_text("{}")
        self.config["roles"]["reasoner"].update(url="http://127.0.0.1:18407/v1",
                                                model="longdoc-full211", checkpoint=str(ckpt))
        calls = []
        def popen(cmd, **kwargs):
            calls.append((cmd, kwargs))
            code = None if "vllm.entrypoints.openai.api_server" in cmd else 0
            return SimpleNamespace(pid=16000 + len(calls), returncode=code, poll=lambda: code)
        with patch.object(launcher.subprocess, "Popen", side_effect=popen), \
             patch.object(launcher, "port_available", return_value=True), \
             patch.object(launcher, "check_gpus") as check, \
             patch.object(launcher, "wait_ready") as ready, \
             patch.object(launcher, "stop_groups") as stop, \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(launcher.launch(args, self.config, dedicated_reasoner=(7, 18407)), 0)
        check.assert_called_once_with([6, 7])
        self.assertEqual(ready.call_args.args[1], [18406, 18407])
        self.assertEqual(ready.call_args.kwargs['expected_models'], ['longdoc-qwen35', 'longdoc-full211'])
        self.assertEqual(len(calls), 3)  # Two vLLM servers and one worker
        for (cmd, kw), gpu, model in zip(calls[:2], ('6', '7'), (self.config["model_path"], str(ckpt))):
            self.assertEqual(kw['env']['CUDA_VISIBLE_DEVICES'], gpu)
            self.assertEqual(cmd[cmd.index('--model') + 1], model)
        self.assertNotIn("longdoc-full211", calls[0][0])
        self.assertNotIn("longdoc-qwen35", calls[1][0])
        self.assertEqual(len(read(root / "runtime.json")["queues"]), 1)
        self.assertEqual(len(stop.call_args_list[-1].args[0]), 2)

    def test_collisions(self):
        for spec in [(6, 18407), (7, 18406), (7, 18407)]:
            with self.assertRaises(ValueError):
                launcher.service_plan(self.config, [[6]], [18406], spec)

    def test_full_llm_diff(self):
        old, new = [train.arguments(mode, 211, self.root, fixed_data=Path("fixed.jsonl"))
                    for mode in ("full", "full_llm")]
        for flag in ("--freeze_aligner", "--freeze_vit"):
            old[old.index(flag)+1] = "true"
        old.insert(old.index("--reward_funcs"), str(train.HERE / "docscope_hybrid_plugin.py"))
        self.assertEqual(new, old + ["--callbacks", "docscope_full_llm"])
        self.assertEqual(new[new.index('--reward_funcs')+1], 'docscope_numeric')
        self.assertNotIn('docscope_hybrid', new)
