"""CPU-only tests for the shared Gold and Locator answer scoring paths."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent.logging import atomic
from agent.loop import FINAL_REASONER_SOURCE
from training.docscope_grpo import structured_judge
from training.docscope_grpo.structured_answers import SCHEMA
from training.locator_grpo import checks
from training.locator_grpo.reward import (
    joint_detail,
    policy_submission,
    score_answer,
    score_answers,
)
from training.locator_grpo.session import Audit
from training.reasoner_rl.docscope import jsonl, lines

REF = {
    "qid": "color",
    "question": "Which color?",
    "is_answerable": True,
    "kind": "text",
    "gold": "blue",
    "aliases": [],
    "schema": SCHEMA,
}


def submission(pages, answer="blue", source="model"):
    status = "insufficient" if answer is None else "answerable"
    return {"status": status, "answer": answer, "source": source, "pages": pages}


def trajectory(*calls):
    return {"qid": REF["qid"], "submitted": calls[-1]["pages"] if calls else [], "submissions": list(calls)}


class AnswerTest(unittest.TestCase):
    def test_recovered_answers_without_format_penalty(self):
        self.assertEqual(score_answer(submission([2]), REF)["score"], 1)
        self.assertEqual(score_answer({"status": "insufficient"}, REF)["score"], 0)
        self.assertEqual(score_answer({"status": "protocol_error"}, REF)["score"], 0)
        with self.assertRaises(ValueError):
            score_answer({"status": "network_error"}, REF)
        with self.assertRaisesRegex(ValueError, "qid"):
            score_answer({"status": "answerable", "answer": "blue", "qid": "other"}, REF)
        ref = dict(REF, kind="unordered", gold=["blue", "red"], item_aliases=[[], []], literal_items=True)
        for answer in (["blue", "blue"], '["blue", "blue"]'):
            record = score_answer(submission([2], answer), ref)
            self.assertEqual(record["route"], "list_rule")
            self.assertEqual(record["score"], 0.5)
        self.assertEqual(score_answer(submission([2], '["blue"]'), REF)["score"], 1)

    def test_incomplete_judgments_and_shared_cache(self):
        pred = submission([2], "azure")
        self.assertIsNone(score_answer(pred, REF)["score"])
        judge = Mock(return_value=(1, {"judge_key": "key"}))
        rows = score_answers([pred, pred], [REF, REF], judge=judge)
        judge.assert_called_once_with(REF, "blue", "azure")
        self.assertEqual([x["score"] for x in rows], [1, 1])
        self.assertEqual(rows[1]["judge_key"], "key")
        judge.side_effect = RuntimeError("Judge unavailable")
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            score_answer(pred, REF, judge=judge)

    def test_logged_submission_uses_call_snapshot(self):
        audit = Audit()
        audit.context = {"source": "model"}
        result = {"_input_pages": [2], "status": "answerable", "answer": "blue", "analysis": "private"}
        audit.emit("tool_result", name="call_reasoner", outcome={"ok": True, "result": result})
        self.assertEqual(audit.submissions, [submission([2])])
        with self.assertRaisesRegex(RuntimeError, "http_503"):
            audit.emit(
                "tool_result",
                name="call_reasoner",
                outcome={"ok": False, "error": {"code": "http_503", "message": "offline"}},
            )

    def test_last_generated_submission_only(self):
        fallback = submission([1, 2], source=FINAL_REASONER_SOURCE)
        for info in (trajectory(), trajectory(fallback)):
            self.assertIsNone(policy_submission(info))
            self.assertEqual(joint_detail(info, [1, 2])["score"], 0)
        earlier = submission([1], None)
        info = trajectory(earlier, fallback)
        info["stored"] = [1, 2, 3]
        self.assertEqual(policy_submission(info), earlier)
        detail = joint_detail(info, [1, 2], score_answer(earlier, REF))
        self.assertEqual(detail["pages"], [1])
        self.assertEqual(detail["answer_score"], 0)
        self.assertAlmostEqual(detail["score"], 0.5 * 5 / 9)
        correction = submission([1, 2], source="controller_correction")
        info = trajectory(earlier, correction)
        self.assertEqual(joint_detail(info, [1, 2], score_answer(correction, REF))["score"], 1)
        with self.assertRaises(ValueError):
            joint_detail(info, [1, 2], score_answer(submission([2], "azure"), REF))
        with self.assertRaises(ValueError):
            joint_detail(info, [1, 2], score_answer(correction, dict(REF, qid="other")))

    def test_installed_swift_persists_diagnostics_on_sample(self):
        import torch
        from swift.rl_core.data import OnPolicySample
        from swift.rl_core.grpo_algorithm import score_completions

        from training.locator_grpo.locator_train import orms

        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, LOCATOR_RUN=str(root)))
        atomic(root / "run.json", {"reward_mode": "joint_v1"})
        atomic(root / "gold.json", {"color": [2]})
        atomic(root / "answers.json", {"color": REF})
        judge = Mock(return_value=(0, {"judge_key": "k"}))
        self.enterContext(patch("training.docscope_grpo.structured_judge.from_env", return_value=judge))
        infos = [
            trajectory(submission([2])),
            trajectory(submission([2], "orange")),
            trajectory(submission([2], source=FINAL_REASONER_SOURCE)),
            trajectory(),
        ]
        samples = [
            OnPolicySample(
                messages=[{"role": "assistant", "content": "irrelevant Locator XML"}],
                request_id=f"r{i}",
                extra={"solution": json.dumps({"qid": "color"})},
                rollout_infos=info,
            )
            for i, info in enumerate(infos)
        ]
        orm = orms["locator_joint_v1"]()
        scores = score_completions(samples, [orm], [None], False, torch.device("cpu"))
        self.assertEqual(scores[:, 0].tolist(), [1.0, 0.5, 0.0, 0.0])
        self.assertEqual(samples[1].rollout_infos["reward_detail"]["judge_key"], "k")
        judge.side_effect = RuntimeError("Judge unavailable")
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            score_completions(samples, [orm], [None], False, torch.device("cpu"))
        with patch("training.locator_grpo.locator_train.dist") as dist:
            dist.is_initialized.return_value = True
            dist.get_rank.return_value = 1
            dist.get_world_size.return_value = 2
            dist.all_gather_object.side_effect = lambda out, v: out.__setitem__(1, v)
            with self.assertRaisesRegex(RuntimeError, "before update.*rank 1.*unavailable"):
                score_completions(samples, [orm], [None], False, torch.device("cpu"))

    def test_probe_and_offline_replay(self):
        import torch

        from training.docscope_grpo import docscope_lora_probe as base
        from training.locator_grpo import locator_train as plugin

        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, LOCATOR_RUN=str(root), DOCSCOPE_CACHE=str(root)))
        self.enterContext(patch("httpx.Client.post", side_effect=AssertionError("Offline test")))
        trainer_dir = root / "trainer"
        atomic(
            root / "run.json",
            {
                "reward_mode": "joint_v1",
                "steps": 1,
                "start": 0,
                "identity": "test",
                "adapter_before": None,
                "devices": {"rollout": [2]},
            },
        )
        atomic(root / "pages.json", {})
        atomic(root / "gold.json", {"color": [2]})
        atomic(root / "answers.json", {"color": REF})
        solution = json.dumps({"qid": "color", "bench_row": 0})
        jsonl(root / "fixed.jsonl", [{"solution": solution}])
        atomic(trainer_dir / "checkpoint-1/trainer_state.json", {"log_history": [{"step": 1, "loss": 1}]})
        judge = structured_judge.from_env(None, root)
        key = judge.requests(REF, "blue", "azure")[0]
        path = judge.cache / f"{key}.json"
        judge._save(path, '{"answer_score":1}', 1, 1)
        infos = [
            trajectory(submission([1], "azure")),
            trajectory(submission([2], source=FINAL_REASONER_SOURCE)),
        ]
        for i, info in enumerate(infos):
            info.update(
                request_id=str(i),
                replica=i,
                probe=["probe"],
                num_turns=1,
                stop="done",
                page_ids=[1],
                turns=[{"length": 1}],
            )
        rewards = plugin.JointReward()([], [solution] * len(infos), infos)
        self.assertEqual(rewards, [0.5, 0])

        # Exercise the actual LocatorProbe collection hook and JSON writer,
        # bypassing only the unrelated model, token and distributed checks.
        trainer = Mock(
            enable_server_multi_turn=True,
            rollout_enable_lora=False,
            async_generate=False,
            overlong_filter=False,
            _last_loaded_step=0,
        )
        trainer.template.padding_free = False
        state = SimpleNamespace(global_step=0)
        probe = plugin.LocatorProbe(None, trainer)
        probe.root, probe.zero, probe.rank, probe.world = trainer_dir, True, 0, 1
        self.enterContext(patch.object(base.SyncProbe, "on_train_begin"))
        self.enterContext(patch.object(base, "check_step"))
        self.enterContext(patch.object(plugin, "check_tokens"))
        self.enterContext(patch.object(plugin, "install_action_logps"))
        self.enterContext(patch.object(torch.cuda, "max_memory_allocated", return_value=0))
        self.enterContext(
            patch.object(plugin.dist, "all_gather_object", side_effect=lambda out, v: out.__setitem__(0, v))
        )
        probe.on_train_begin(None, state, None)
        probe.previous = "after"
        base.LoRAProbe.on_step_begin(probe, None, state, None)
        probe.batch = len(infos)
        probe.local.update(
            sent="sent", backend="zero2", gc=True, rows=[0, 0], rewards=rewards, advantages=[1, -1]
        )
        batch = SimpleNamespace(old_per_token_logps=torch.ones(1), completion_mask=torch.tensor([True]))
        trainer._postprocess_batch(
            [SimpleNamespace(rollout_infos=t) for t in infos],
            [{"model_inputs": {}, "grpo_batch": batch}] * len(infos),
        )
        probe.last_end, probe.norm = None, 1.0
        state.global_step = 1
        probe.on_step_end(None, state, None)
        log = trainer_dir / "probe.jsonl"
        event = next(iter(lines(log)))
        saved = event["ranks"][0]["trajectories"]
        self.assertEqual(saved, infos)

        self.enterContext(patch.object(checks, "checkpoint"))
        self.enterContext(patch.object(checks, "check_step", return_value=0))
        summary = checks.check(root)
        self.assertEqual(summary["with_policy_submission"], 1)
        self.assertEqual(summary["with_reasoner_submission"], 2)
        self.assertEqual(summary["mean_reward"], 0.25)
        self.assertEqual(summary["mean_answer_score"], 0.5)
        self.assertEqual(summary["mean_page_f2"], 0)
        saved[0]["reward_detail"]["answer_score"] = 0
        jsonl(log, [event])
        with self.assertRaisesRegex(ValueError, "reward"):
            checks.check(root)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "offline replay"):
            checks.check(root)
