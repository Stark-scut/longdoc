"""Validate isolated text-only replicas without opening sockets or probing GPUs."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from training.mmprolong_grpo.throughput import servers


class JudgeServersTests(unittest.TestCase):
    def test_judge_and_image_modes(self):
        cmd = servers.command("text-judge", 25266, limit=128, judge=True)
        for flag, value in (
            ("--served-model-name", "text-judge"),
            ("--port", "25266"),
            ("--host", "127.0.0.1"),
            ("--max-num-seqs", "128"),
            ("--max-model-len", "8192"),
            ("--tensor-parallel-size", "1"),
            ("--dtype", "bfloat16"),
            ("--chat-template-content-format", "openai"),
            ("--default-chat-template-kwargs", '{"enable_thinking":false}'),
            ("--reasoning-parser", "qwen3"),
        ):
            self.assertEqual(cmd[cmd.index(flag) + 1], value)
        self.assertEqual(
            json.loads(cmd[cmd.index("--limit-mm-per-prompt") + 1]),
            {"image": 0, "video": 0},
        )
        self.assertNotIn("--mm-processor-kwargs", cmd)
        image = servers.command("pilot", 25166)
        self.assertIn("--mm-processor-kwargs", image)
        self.assertEqual(
            json.loads(image[image.index("--limit-mm-per-prompt") + 1])["image"][
                "count"
            ],
            4,
        )

    def test_judge_replica_lifecycle(self):
        gpus, ports = [6, 7], [25266, 25267]
        devices = {gpu: {"uuid": f"GPU-{gpu}"} for gpu in gpus}
        children = [Mock(pid=11), Mock(pid=12)]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(servers, "os", environ={}, getenv=Mock(return_value="")),
            patch.object(servers, "preflight", return_value=devices) as check,
            patch.object(servers, "_wait") as wait,
            patch.object(servers, "_stop") as stop,
            patch.object(servers.subprocess, "Popen", side_effect=children) as spawn,
            redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp)
            with servers.replicas(
                root, gpus, ports, "judge", limit=128, judge=True, lock_dir=root
            ) as procs:
                self.assertEqual(procs, children)
            check.assert_called_once_with(gpus, ports)
            wait.assert_called_once_with(children, ports, "judge", 1200)
            stop.assert_called_once_with(children)
            for gpu, port, call in zip(gpus, ports, spawn.call_args_list, strict=True):
                self.assertEqual(
                    call.args[0], servers.command("judge", port, limit=128, judge=True)
                )
                self.assertEqual(call.kwargs["env"]["CUDA_VISIBLE_DEVICES"], str(gpu))
                self.assertTrue(call.kwargs["start_new_session"])
                self.assertTrue((root / f".gpu{gpu}.lock").exists())
