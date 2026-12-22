"""Offline checks for the two Locator experiments."""
import json
import os
from unittest.mock import Mock, patch

import httpx

from agent.config import validate
from agent.loop import validate_history
from agent.tools import Tools
from agent.evidence import EvidenceMemory
from agent import launcher, retrieval
from evaluations.agent import run_locator_ab as pair
from test_agent import Base, reply, tool
from test_agent_initial_search import events_of
from test_agent_status import status_of


class LocatorExperiments(Base):
    def setUp(self):
        super().setUp()
        self.config.update(initial_search=True, controller_final_reasoner=True,
                           reserve_store_round=True, locator_prompt="locator_v2.txt")

    def play(self, actions):
        self.locator = []
        def handler(request):
            body = json.loads(request.content)
            if not body.get("tools"):
                answer = {"role": "assistant", "content": '{"status":"answerable","answer":"red"}'}
                return httpx.Response(200, json=reply(answer))
            i = len(self.locator)
            self.locator.append(body)
            return httpx.Response(200, json=reply(tool(*actions[i], f"loc{i}"), "tool_calls"))
        return self.run_agent(handler)

    def test_reserved_rounds_and_model_selects_stored_subset(self):
        self.config.update(max_rounds=15)
        result, audit = self.play([("search", {"query": "color"})] * 11 + [
            ("read_page", {"pages": [0, 1]}), ("store", {"pages": [0]})])
        self.assertEqual(result["rounds"], 15)
        self.assertEqual(result["evidence_pages"], [0])
        self.assertEqual(result["controller_fallback_calls"], 1)
        self.assertEqual(result["raw_answer"], "red")
        self.assertEqual(audit.requests, {"locator": 13, "reasoner": 1})
        initial = status_of(self.locator[0]["messages"][0])
        self.assertIn("Remaining decision rounds (including current): 13", initial)
        self.assertNotIn("Top unread candidates", initial)
        for body, name in zip(self.locator[-2:], ["read_page", "store"]):
            self.assertEqual(body["tool_choice"], {"type": "function", "function": {"name": name}})
            self.assertEqual([t["function"]["name"] for t in body["tools"]], [name])
        last = self.locator[-1]
        self.assertIn("Remaining decision rounds (including current): 1", status_of(last["messages"][-1]))
        self.assertEqual(last["tools"][0]["function"]["parameters"]["properties"]["pages"]["items"]["enum"], [0, 1])
        validate_history(events_of(audit)[-1]["messages"])

    def test_final_decision_allows_submission_and_refuses_new_search(self):
        result, audit = self.play([("read_page", {"pages": [0]}), ("store", {"pages": [0]}),
                                   ("read_page", {"pages": [1]}), ("search", {"query": "color"})])
        self.assertEqual([t["function"]["name"] for t in self.locator[-1]["tools"]], ["store", "call_reasoner"])
        self.assertEqual(result["controller_fallback_calls"], 1)
        self.assertEqual(result["evidence_pages"], [0])
        errors = [e["outcome"]["error"]["code"] for e in events_of(audit)
                  if e["event"] == "tool_result" and not e["outcome"]["ok"]]
        self.assertEqual(errors, ["round_restriction"])

    def test_failed_read_never_forces_a_fabricated_store(self):
        self.config.update(max_rounds=4)
        result, audit = self.play([("read_page", {"pages": [42]})])
        self.assertEqual(result["evidence_pages"], [])
        self.assertEqual(result["controller_fallback_calls"], 0)
        self.assertEqual(len(self.locator), 1)
        self.assertTrue(any(e["event"] == "locator_skipped" for e in events_of(audit)))

    def test_b_tracks_best_rank_without_recommending_read_pages(self):
        self.config.update(locator_prompt="locator_v3.txt", show_unread_candidates=True)
        result, _ = self.play([("search", {"query": "Details"}), ("read_page", {"pages": [0]}),
                               ("store", {"pages": [0]}), ("call_reasoner", {"scope": "all"})])
        self.assertEqual(result["raw_answer"], "red")
        initial = self.locator[0]["messages"][0]
        self.assertIn("CHOOSING PAGES", initial["content"])
        self.assertIn('"page": 0, "source": "initial", "rank": 1', status_of(initial))
        after_read = status_of(self.locator[2]["messages"][-1])
        candidates = next(s for s in after_read.splitlines() if "Top unread candidates" in s)
        self.assertNotIn('"page": 0', candidates)
        self.assertIn('"page": 1, "source": "supplementary", "rank": 1', candidates)

    def test_unread_list_is_bounded_and_deterministic(self):
        memory = EvidenceMemory(self.documents["doc.pdf"])
        tools = Tools("", memory, None, None, self.config)
        tools.candidate_ranks = {i: (i + 1, "initial") for i in range(10)}
        tools.candidate_ranks[9] = (1, "supplementary")
        memory.read_pages.add(1)
        self.assertEqual([x["page"] for x in tools.unread_candidates()], [0, 9, 2, 3, 4])

    def test_guard_requires_controller_and_sufficient_budget(self):
        for args in ({"max_rounds": 3}, {"controller_final_reasoner": False}):
            with self.assertRaisesRegex(ValueError, "reserve-store-round"):
                validate({**self.config, **args})

    def test_shared_service_waits_for_slower_experiment(self):
        server, first, second = Mock(), Mock(returncode=0), Mock(returncode=0)
        server.poll.return_value = None
        first.poll.return_value = 0
        second.poll.side_effect = [None, 0]
        jobs = {name: ([], {"GPU_IDS": ids, "CONCURRENCY": "24"}) for name, ids in (("A", "0,3"), ("B", "4,5"))}
        with patch.object(pair, "launch", side_effect=[server, first, second]) as launch, \
             patch.object(pair, "wait_for_retriever"), patch("builtins.print"), \
             patch.object(pair.time, "sleep", side_effect=lambda _: server.terminate.assert_not_called()):
            self.assertEqual(pair.supervise(self.root, 6, {"url": "test"}, [], jobs), 0)
        self.assertEqual(launch.call_count, 3)
        self.assertEqual(launch.call_args_list[0].args[1]["CUDA_VISIBLE_DEVICES"], "6")
        server.terminate.assert_called_once()
        first.terminate.assert_not_called()
        second.terminate.assert_not_called()

    def test_service_failure_stops_both_launchers(self):
        server, first, second = Mock(), Mock(), Mock()
        server.poll.return_value = 1
        first.poll.return_value = second.poll.return_value = None
        jobs = {name: ([], {"GPU_IDS": ids, "CONCURRENCY": "24"}) for name, ids in (("A", "0,3"), ("B", "4,5"))}
        with patch.object(pair, "launch", side_effect=[server, first, second]), \
             patch.object(pair, "wait_for_retriever"), patch("builtins.print"), \
             self.assertRaisesRegex(RuntimeError, "ColEmbed exited"):
            pair.supervise(self.root, 6, {"url": "test"}, [], jobs)
        for child in (first, second):
            child.terminate.assert_called_once()
            child.wait.assert_called_once()

    def test_recovery_keeps_borrowed_service_when_a_finishes_first(self):
        agent = Mock(returncode=0)
        agent.poll.return_value = 0
        jobs = {"A": (["agent"], {"GPU_IDS": "0,3", "CONCURRENCY": "24"})}
        lock = self.root / ".pair.lock"
        with lock.open("a") as original, lock.open("a") as recovery, \
             patch.object(pair, "launch", return_value=agent) as launch, \
             patch.object(pair, "check_service") as health, patch("builtins.print"):
            self.assertTrue(pair.try_lock(original))
            self.assertEqual(pair.supervise(self.root, 6, {"url": "test"}, [], jobs, pair_lock=recovery), 0)
            self.assertFalse(pair.try_lock(recovery))
            health.assert_called_once()
            self.assertEqual(launch.call_count, 1)
            self.assertEqual(launch.call_args.args[0], ["agent"])

    def test_recovery_starts_own_retriever_only_after_b_exits(self):
        agent, server = Mock(returncode=0), Mock()
        agent.poll.side_effect = [None, None, 0]
        server.poll.return_value = None
        jobs = {"A": (["agent"], {"GPU_IDS": "0,3", "CONCURRENCY": "24"})}
        lock = self.root / ".pair.lock"
        with lock.open("a") as original, lock.open("a") as recovery, \
             patch.object(pair, "launch", side_effect=[agent, server]) as launch, \
             patch.object(pair, "check_gpus") as check, patch.object(pair, "check_service"), \
             patch.object(pair, "wait_for_retriever"), patch("builtins.print"), \
             patch.object(pair.time, "sleep", side_effect=lambda _: original.close()):
            self.assertTrue(pair.try_lock(original))
            self.assertEqual(pair.supervise(self.root, 6, {"url": "test"}, ["server"], jobs, pair_lock=recovery), 0)
            self.assertEqual([call.args[0] for call in launch.call_args_list], [["agent"], ["server"]])
            self.assertEqual(launch.call_args.args[1]["CUDA_VISIBLE_DEVICES"], "6")
            check.assert_called_once_with([6])
            server.terminate.assert_called_once()

    def test_temporary_gpu_occupancy(self):
        busy = Mock(stdout="0, 46927, 49140, 72\n")
        idle = Mock(stdout="0, 48577, 49140, 0\n")
        with patch.dict(os.environ, AGENT_GPU_WAIT_SECONDS="180"), \
             patch.object(launcher.subprocess, "run", side_effect=[busy, idle]), \
             patch.object(launcher.time, "sleep") as delay, patch("builtins.print"):
            launcher.check_gpus([0])
            delay.assert_called_once_with(5)
        with patch.dict(os.environ, AGENT_GPU_WAIT_SECONDS="0"), \
             patch.object(launcher.subprocess, "run", return_value=busy), self.assertRaises(launcher.GPUOccupied):
            launcher.check_gpus([0])

    def test_recovery_retries_transport_failures_only(self):
        service = {"url": "http://localhost:18106", "index_id": "expected"}
        request = httpx.Request("POST", service["url"] + "/search")
        body = {"index_id": "expected", "hits": [{"page": 1, "score": 0.5}]}
        responses = [httpx.ConnectError("restarting"), httpx.Response(200, json=body, request=request),
                     httpx.Response(200, json=dict(body, index_id="other"), request=request)]
        with patch.dict(os.environ, COLEMBED_RECONNECT_SECONDS="900"), \
             patch.object(httpx.Client, "post", side_effect=responses) as post, \
             patch.object(retrieval.time, "sleep") as delay:
            self.assertEqual(retrieval.rank_pages(service, "doc", "color", 1, {1}), [(1, 0.5)])
            with self.assertRaisesRegex(retrieval.Failure, "different page index"):
                retrieval.rank_pages(service, "doc", "color", 1, {1})
            delay.assert_called_once_with(2)
            self.assertEqual(post.call_count, 3)
