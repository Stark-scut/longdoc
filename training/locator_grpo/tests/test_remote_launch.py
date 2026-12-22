"""Exercise the cn5/cn7 launch flow without an SSH connection, models or GPUs."""

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import httpx

from agent.logging import read
from training.locator_grpo import cn7, launch


class RemoteLaunchTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ, DOCSCOPE_JUDGE="http://127.0.0.1:28785/v1", DOCSCOPE_JUDGE_MODEL="p2-extract-v3"
            )
        )
        self.plan = {"index_id": "docscope", "documents": {"doc": {"pages": [{}, {}]}}}
        self.rows = [
            {"qid": str(i), "question": "query", "doc_id": "doc", "pages": [1]} for i in range(512)
        ]
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(launch.dataset, "load", return_value=(self.rows, self.plan)))
        self.enterContext(patch.object(launch.data, "policy", return_value="policy"))
        self.enterContext(patch.object(launch, "sha", return_value="abc"))
        self.enterContext(
            patch.object(launch.pair, "start", side_effect=AssertionError("Unexpected launch"))
        )
        self.enterContext(
            patch.object(launch.launcher, "check_gpus", side_effect=AssertionError("GPU access"))
        )

    def test_services_and_fail_before_gpu(self):
        cards = {28522: ("longdoc-lora458", 65536), 28785: ("p2-extract-v3", 16384)}
        visited = []

        def fake(req):
            visited.append(req.url.port)
            self.assertEqual(req.method, "GET")
            if req.url.port == 28406:
                self.assertEqual(req.url.path, "/health")
                return httpx.Response(200, json={"index_id": "docscope"})
            self.assertEqual(req.url.path, "/v1/models")
            model, context = cards[req.url.port]
            return httpx.Response(200, json={"data": [{"id": model, "max_model_len": context}]})

        client = httpx.Client
        self.enterContext(
            patch(
                "httpx.Client", side_effect=lambda **kw: client(transport=httpx.MockTransport(fake), **kw)
            )
        )
        cn7.check_services("docscope")
        self.assertCountEqual(visited, [28406, 28522, 28785])
        with self.assertRaisesRegex(RuntimeError, "different page index"):
            cn7.check_services("other")
        cards[28785] = ("docscope-judge", 4096)
        output = self.root / "failed"
        with (
            patch.object(sys, "argv", ["run", "--cn7", "--output", str(output)]),
            self.assertRaisesRegex(SystemExit, "p2-extract-v3"),
        ):
            launch.main()
        self.assertFalse(output.exists())

    def test_train_only_local_roles_and_resume(self):
        output = self.root / "eight"
        for ids in ([1, 5, 1, 7], [0, 1, 2], [-1, 0, 1, 2]):
            with self.assertRaises(ValueError):
                launch.cn7_layout(ids)
        self.assertEqual(launch.cn7_layout([1, 5, 6, 7]), {"train": [1, 5], "rollout": [6, 7]})
        used = []
        role = Mock()
        role.poll.return_value = 0
        role.returncode = 0

        def start(cmd, ids, log, **env):
            used.append((log.stem, ids))
            return role

        with (
            patch.object(sys, "argv", ["run", "--cn7", "--output", str(output), "--port-offset", "20"]),
            patch.object(launch.launcher, "check_gpus") as gpu_check,
            patch.object(launch.launcher, "port_available", return_value=True) as ports,
            patch.object(launch.cn7, "check_services"),
            patch.object(launch, "rank_pages") as rank,
            patch.object(launch, "ready"),
            patch.object(launch.pair, "start", side_effect=start),
            patch.object(launch.launcher, "stop_groups"),
            patch.object(launch.checks, "check_inputs"),
            patch.object(launch.checks, "check", return_value={"status": "verified"}),
        ):
            launch.main()
        run = read(output / "run.json")
        self.assertEqual(run["steps"], 8)
        self.assertEqual((run["context"], run["max_images"]), (32768, 32))
        self.assertEqual(run["ports"], {"rollout": 18543, "group": 51273, "reason": 28522, "search": 28406})
        self.assertEqual(rank.call_args.args[0]["url"], "http://127.0.0.1:28406")
        self.assertEqual([c.args[0] for c in ports.call_args_list], [18543, 51273])
        gpu_check.assert_called_once_with([0, 1, 2, 3, 4, 5])
        self.assertEqual(used, [("rollout", [4, 5]), ("train", [0, 1, 2, 3])])
        self.assertEqual(set(run["commands"]), {"rollout", "train"})
        rollout = run["commands"]["rollout"]
        train = run["commands"]["train"]
        self.assertIn("--nproc-per-node=4", train)

        def arg(cmd, flag):
            return cmd[cmd.index(flag) + 1]

        self.assertEqual(arg(train, "--gradient_accumulation_steps"), "4")
        self.assertEqual(arg(train, "--max_length"), "32768")
        self.assertEqual(arg(train, "--save_steps"), "8")
        self.assertEqual(arg(train, "--reward_funcs"), "locator_joint_v1")
        self.assertEqual(arg(rollout, "--vllm_data_parallel_size"), "2")
        self.assertEqual(arg(rollout, "--vllm_max_model_len"), "32768")
        self.assertEqual(json.loads(arg(rollout, "--vllm_limit_mm_per_prompt"))["image"]["count"], 32)
        ckpt = output / "trainer/checkpoint-8"
        with patch.object(launch.checks, "checkpoint", return_value=(8, "last")) as checkpoint:
            _, _, resume = launch.prepare(self.root / "next", 128, ckpt, launch.PORTS, run["devices"])
        checkpoint.assert_called_once_with(ckpt, run["identity"], expected_world=4)
        self.assertEqual(resume["start"], 8)
        cmd = resume["commands"]["train"]
        self.assertEqual(arg(cmd, "--resume_from_checkpoint"), str(ckpt))
        self.assertEqual(arg(cmd, "--max_steps"), "128")
        self.assertEqual(arg(cmd, "--save_steps"), "32")
        self.assertEqual(arg(cmd, "--save_total_limit"), "4")
