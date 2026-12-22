"""Offline tests. Never start a service or inspect live devices."""

import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from training.mmprolong_grpo import rollout
from training.mmprolong_grpo.pilot_store import Store
from training.mmprolong_grpo.throughput import servers


def fake_reply(qid, alias):
    return {
        "id": f"reply-{qid}",
        "model": alias,
        "choices": [
            {
                "index": i,
                "finish_reason": "length" if i == 7 else "stop",
                "message": {"content": f"{qid} draw {i}"},
            }
            for i in reversed(range(8))
        ],
        "usage": {"prompt_tokens": 2048, "completion_tokens": 1440},
    }


class PilotTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rows = [
            {
                "qid": str(i),
                "seed": 8 * i,
                "question": "q",
                "ref_sha": "ref",
                "image_sha256": ["x"],
                "pages": [1],
            }
            for i in range(6)
        ]
        self.config = dict.fromkeys(
            ("prompt_sha", "template_sha", "sampling_sha", "pilot_sha", "run_id"),
            "stable",
        )
        self.store = Store(self.root, self.rows, self.config)
        self.store.initialize()

    def test_limit(self):
        for cmd, limit in [
            (servers.command("alias", 25166), "96"),
            (servers.command("alias", 25166, limit=128), "128"),
            (servers.command("alias", 25166, limit=256), "256"),
        ]:
            self.assertEqual(cmd[cmd.index("--max-num-seqs") + 1], limit)

    def test_resume_and_export(self):
        self.store.commit(1, 7, "previous", fake_reply(1, "previous"), 1.0)
        store = Store(self.root, self.rows, self.config)
        self.assertEqual(store.pending(), [0, 2, 3, 4, 5])
        folder = self.root / "run_test"
        folder.mkdir()

        def respond(client, port, body):
            req = json.loads(body)
            self.assertEqual(port, 25166 + int(req["qid"]) % 2)
            return fake_reply(req["qid"], req["model"])

        procs = [Mock(), Mock()]
        for proc in procs:
            proc.poll.return_value = None
        with (
            patch.object(
                rollout,
                "request",
                side_effect=lambda r, m: {"qid": r["qid"], "model": m},
            ),
            patch.object(rollout, "_send", side_effect=respond) as send,
            patch.object(
                rollout, "ThreadPoolExecutor", wraps=ThreadPoolExecutor
            ) as pools,
            patch.object(
                servers, "replicas", return_value=nullcontext(procs)
            ) as replicas,
            patch.object(rollout, "Monitor") as metrics,
            redirect_stdout(io.StringIO()),
        ):
            metrics.return_value.__enter__.return_value.summary.return_value = {}
            rollout._run(
                store, store.pending(), folder, [6, 7], [25166, 25167], 128, inflight=32
            )
        self.assertEqual(send.call_count, 5)
        self.assertEqual(
            [c.kwargs["max_workers"] for c in pools.call_args_list], [32, 32]
        )
        self.assertEqual(replicas.call_args.kwargs["limit"], 128)
        self.assertEqual(
            json.loads((folder / "run.json").read_text())["inflight_per_gpu"], 32
        )
        self.assertEqual(json.loads((folder / "progress.json").read_text())["eta_s"], 0)
        self.assertEqual(store.pending(), [])
        output = list(map(json.loads, store.final.read_text().splitlines()))
        self.assertEqual([x["sample_seed"] for x in output], list(range(48)))
        self.assertEqual(sum(x["is_truncated"] for x in output), 6)
        self.assertEqual(output[8]["server"], "previous")
        self.assertEqual(
            json.loads(store.done.read_text())["questions_per_gpu"], {"6": 3, "7": 3}
        )
        store.final.write_text("changed")
        with self.assertRaisesRegex(ValueError, "completion marker"):
            store.pending()

    def test_incomplete_or_wrong_context(self):
        reply = fake_reply(0, "a")
        reply["choices"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.store.commit(0, 6, "a", reply, 0.1)
        self.assertFalse(self.store.path(0).exists())
        self.store.commit(0, 6, "a", fake_reply(0, "a"), 0.1)
        with self.assertRaises(FileExistsError):
            self.store.commit(0, 6, "a", fake_reply(0, "a"), 0.1)
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            Store(self.root, self.rows, {**self.config, "sampling_sha": "new"})
        self.rows[0]["seed"] = 123
        with self.assertRaisesRegex(ValueError, "Checkpoint mismatch"):
            self.store.pending()

    def test_duplicate_response(self):
        for i in range(len(self.rows)):
            self.store.commit(i, 6, "a", fake_reply(0, "a"), 0.1)
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.store.export()
        self.assertFalse(self.store.done.exists())
        self.assertFalse(self.store.final.exists())
