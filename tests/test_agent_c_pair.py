"""CPU checks for full C runs with two independent output budgets."""
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent import launcher
from agent.client import Client
from agent.config import validate
from evaluations.agent import run_locator_ab as pair
from evaluations.agent.run_locator_c_pair import VARIANTS
from test_agent import Base


class FullPair(Base):
    def test_full_only_and_recovery_keep_same_gpu_groups(self):
        args = SimpleNamespace(gpus_a="2,3", gpus_b="4,5", retrieval_gpu=6, base_port=18200,
                               concurrency=24, output_dir=self.root / "out", recover=None)
        with patch.dict(os.environ, MODEL_PATH=self.config["model_path"], COLEMBED_MODEL_DIR=self.config["model_path"]), \
             patch.object(pair, "select_cases"), patch.object(pair, "verify_cohort"), \
             patch.object(pair, "load_index", return_value={"index_id": "index"}):
            ids, ports, _, _, jobs = pair.plan(args, VARIANTS)
            self.assertEqual(ids, [2, 3, 4, 5, 6])
            self.assertEqual(ports, [18202, 18203, 18204, 18205, 18206])
            self.assertEqual(list(jobs), ["C8192", "C3072"])
            for cap, gpus in ((8192, "2,3"), (3072, "4,5")):
                name = f"C{cap}"
                cmd, env = jobs[name]
                self.assertEqual(env["GPU_IDS"], gpus)
                self.assertEqual(env["COLEMBED_URL"], "http://127.0.0.1:18206")
                self.assertEqual(env["OUTPUT_DIR"], str(args.output_dir / name))
                self.assertEqual(cmd[cmd.index("--reasoner-max-tokens") + 1], str(cap))
                self.assertIn("--late-store-round", cmd)
                self.assertFalse({"--limit", "--indices", "--reserve-store-round", "--show-unread-candidates"} & set(cmd))
                args.recover = name
                single = pair.plan(args, VARIANTS)[-1]
                self.assertEqual(list(single), [name])
                self.assertEqual(single[name][0], cmd)
                self.assertEqual(single[name][1]["GPU_IDS"], gpus)

    def test_request_limit_is_role_specific(self):
        self.config.update(max_rounds=15, initial_search=True, controller_final_reasoner=True, late_store_round=True)
        for cap in (8192, 3072):
            self.config["roles"]["reasoner"]["max_tokens"] = cap
            client = Client(validate(self.config), Mock())
            try:
                for role, expected in (("locator", 8192), ("reasoner", cap), ("extractor", 2048)):
                    self.assertEqual(client.request_body(role, [])["max_tokens"], expected)
            finally:
                client.close()

    def test_low_utilization_compute_process_still_blocks_launch(self):
        cards = Mock(stdout="2, 48576, 49140, 0, GPU-2\n4, 48576, 49140, 0, GPU-4\n")
        processes = Mock(stdout="GPU-4\n")
        with patch.dict(os.environ, AGENT_REQUIRE_IDLE="1", AGENT_GPU_WAIT_SECONDS="0"), \
             patch.object(launcher.subprocess, "run", side_effect=[cards, processes, cards, processes]):
            launcher.check_gpus([2])
            with self.assertRaisesRegex(launcher.GPUOccupied, "GPU 4"):
                launcher.check_gpus([4])
