"""CPU-only coverage for the optional Controller search before the first Locator request."""

from dataclasses import replace
import json
from unittest.mock import patch

import httpx

from agent.cli import configuration, parser
from agent.client import Client, Failure
from agent.documents import Document, select_cases
from agent.evaluation import prepare, verify
from agent.evidence_coverage import audit_case, summarize
from agent.logging import Audit, atomic, read
from agent.loop import Agent, validate_history
from agent.tools import INITIAL_SEARCH_SOURCE
from test_agent import Base, reply, role_of, tool


def events_of(audit):
    return [json.loads(line) for line in audit.path.read_text().splitlines()]


class InitialSearchContracts(Base):
    def run_question(self, question, handler, document=None):
        audit = Audit(self.root / "samples/sample_0000/attempt_0001.jsonl")
        client = Client(self.config, audit, httpx.MockTransport(handler))
        try:
            result = Agent(document or self.documents["doc"], client, audit, self.config).run(question)
        finally:
            client.close()
        return result, audit

    def coverage(self, result, audit):
        case = {**self.cases[0], "_sample_index": 0}
        row = {**result, "agent_trace": str(audit.path), "score": 1.0}
        return summarize([audit_case(self.root, case, row, {0})])

    def test_default_is_off_and_cli_can_override_config(self):
        p = parser()
        self.assertFalse(configuration(p.parse_args(["eval"]))["initial_search"])
        path = self.root / "config.json"
        atomic(path, {"initial_search": True})
        self.assertTrue(configuration(p.parse_args(["eval", "--config", str(path)]))["initial_search"])
        self.assertFalse(configuration(p.parse_args(["eval", "--config", str(path), "--no-initial-search"]))[
            "initial_search"])
        self.assertTrue(configuration(p.parse_args(["eval", "--initial-search"]))["initial_search"])
        atomic(path, {"initial_search": 1})
        with self.assertRaisesRegex(ValueError, "initial_search must be a boolean"):
            configuration(p.parse_args(["eval", "--config", str(path)]))

    def test_old_config_without_flag_can_resume_as_disabled(self):
        cases = select_cases(self.config["samples"], "0")
        legacy = dict(self.config)
        legacy.pop("initial_search")
        run = prepare(self.root / "old", legacy, cases)
        verify(self.root / "old", run, self.config)
        enabled = {**self.config, "initial_search": True}
        with self.assertRaisesRegex(ValueError, "Configuration differs"):
            verify(self.root / "old", run, enabled)
        new = self.root / "enabled"
        prepare(new, enabled, cases)
        self.assertTrue(read(new / "run_config.json")["config"]["initial_search"])
        self.assertTrue((new / "snapshot/agent/loop.py").is_file())

    def test_disabled_uses_original_messages_and_legacy_search_trace(self):
        self.config.update(initial_search=False, max_rounds=1)

        def handler(request):
            messages = json.loads(request.content)["messages"]
            self.assertEqual(messages[1], {"role": "user", "content": "What color?"})
            self.assertIn("Completed rounds: 0", messages[0]["content"])
            self.assertIn("- search: 0", messages[0]["content"])
            self.assertNotIn("initial ranked search results", messages[0]["content"])
            return httpx.Response(200, json=reply(tool("search", {"query": "color"}, "native"), "tool_calls"))

        result, audit = self.run_question("What color?", handler)
        self.assertEqual(result["tool_counts"], {"search": 1})
        search, = (e for e in events_of(audit) if e["event"] == "tool_result")
        self.assertEqual(search["tool_call_id"], "native")
        self.assertEqual(search["source"], "model")
        coverage = self.coverage(result, audit)
        self.assertEqual(coverage["first_search_all"], 1)
        self.assertEqual(coverage["searched_all"], 1)
        self.assertEqual(coverage["initial_search_attempted"], 0)

    def test_initial_observation_uses_exact_question_and_ordinary_tools_continue(self):
        self.config.update(initial_search=True, colembed={"index_id": "test"})
        question = "What color is the item on page 1?\nUse the legend."
        locator_calls = []

        def handler(request):
            body = json.loads(request.content)
            if role_of(body) != "locator":
                self.assertNotIn("<initial_search_result>", json.dumps(body))
                return httpx.Response(200, json=reply({"role": "assistant", "content":
                                                     '{"status":"answerable","answer":"red"}'}))
            messages = body["messages"]
            validate_history(messages)
            locator_calls.append(body)
            turn = len(locator_calls)
            if turn == 1:
                self.assertEqual(rank.call_count, 1)
                self.assertEqual(rank.call_args.args[:4], (self.config["colembed"], "doc", question, 2))
                self.assertEqual([m["role"] for m in messages], ["system", "user"])
                original, observation = messages[1]["content"]
                self.assertEqual(original, {"type": "text", "text": question})
                tag, payload, close = observation["text"].splitlines()
                self.assertEqual((tag, close), ("<initial_search_result>", "</initial_search_result>"))
                parsed = json.loads(payload)
                self.assertEqual(parsed["result"], [{"page": 1, "score": 4.0, "snippet": "Details"},
                                                    {"page": 0, "score": 3.0, "snippet": "Colors\nOCR_SENTINEL"}])
                self.assertEqual(parsed["evidence_pages"], [])
                for text in ("Current decision round: 2/6", "Completed rounds: 1",
                             "Remaining decision rounds (including current): 5", "- search: 1",
                             "Read pages: []", "Stored pages: []", "expand the retrieval depth"):
                    self.assertIn(text, messages[0]["content"])
                action = tool("search", {"query": "OCR", "top_k": 1}, "supplement")
            elif turn == 2:
                action = tool("read_page", {"pages": [0]}, "read")
            else:
                action = tool("store", {"pages": [0]}, "store")
                action["tool_calls"] += tool("call_reasoner", {"scope": "all"}, "reason")["tool_calls"]
            return httpx.Response(200, json=reply(action, "tool_calls"))

        with patch("agent.tools.rank_pages", side_effect=[[(1, 4.0), (0, 3.0)], [(0, 5.0)]]) as rank:
            result, audit = self.run_question(question, handler)
        self.assertEqual(rank.call_count, 2)
        self.assertEqual(rank.call_args.args[2:4], ("OCR", 1))
        self.assertEqual(result["raw_answer"], "red")
        self.assertEqual(result["rounds"], 4)
        self.assertEqual(result["tool_counts"], {"search": 2, "read_page": 1, "store": 1, "call_reasoner": 1})
        self.assertEqual(result["tool_calls"], 5)
        self.assertEqual(audit.requests["locator"], 3)

        events = events_of(audit)
        first, = (e for e in events if e["event"] == "tool_result" and e["source"] == INITIAL_SEARCH_SOURCE)
        self.assertEqual(first["round"], 1)
        self.assertEqual(first["arguments"], {"query": question, "top_k": 2})
        self.assertNotIn("tool_call_id", first)
        self.assertGreaterEqual(first["seconds"], 0)
        locator_events = [e for e in events if e.get("role") == "locator"]
        self.assertTrue(all(e["sequence"] > first["sequence"] for e in locator_events))
        self.assertEqual([e["round"] for e in locator_events if e["event"] == "llm_request"], [2, 3, 4])
        coverage = self.coverage(result, audit)
        self.assertEqual(coverage["initial_search_all"], 1)
        self.assertEqual(coverage["first_search_all"], 1)

    def test_top_ten_consumes_one_of_fifteen_rounds(self):
        small = self.documents["doc"]
        document = Document(small.doc_id, {i: replace(small.pages[0], index=i) for i in range(12)})
        self.config.update(initial_search=True, max_rounds=15, colembed={"index_id": "test"})

        def handler(request):
            turn = len(json.loads(request.content)["messages"])
            return httpx.Response(200, json=reply(tool("search", {"query": "more", "top_k": 1}, f"extra{turn}"),
                                                 "tool_calls"))

        def rank(config, doc_id, query, k, pages):
            return [(p, 0.0) for p in list(pages)[:k]]

        with patch("agent.tools.rank_pages", side_effect=rank) as retrieval:
            result, audit = self.run_question("Original question?", handler, document)
        initial, *supplement = retrieval.call_args_list
        self.assertEqual(initial.args[2:4], ("Original question?", 10))
        self.assertEqual([c.args[2:4] for c in supplement], [("more", 1)] * 14)
        self.assertEqual(result["tool_calls"], 15)
        self.assertEqual(result["rounds"], 15)
        self.assertEqual(result["stop_reason"], "max_rounds")
        self.assertEqual(audit.requests["locator"], 14)

    def test_failed_initial_search_counts_as_action_and_allows_search_recovery(self):
        self.config.update(initial_search=True, max_rounds=4, colembed={"index_id": "test"})

        def handler(request):
            body = json.loads(request.content)
            if role_of(body) == "reasoner":
                return httpx.Response(200, json=reply({"role": "assistant", "content":
                                                     '{"status":"answerable","answer":"red"}'}))
            system, user, *history = body["messages"]
            if not history:
                self.assertIn("initial search failed", system["content"])
                self.assertIn("- search: 1", system["content"])
                self.assertIn("synthetic retriever timeout", user["content"][1]["text"])
                answer = tool("search", {"query": "supplement", "top_k": 1}, "next")
            elif len(history) == 2:
                answer = tool("read_page", {"pages": [0]}, "read")
            else:
                answer = tool("store", {"pages": [0]}, "store")
                answer["tool_calls"] += tool("call_reasoner", {"scope": "all"}, "reason")["tool_calls"]
            return httpx.Response(200, json=reply(answer, "tool_calls"))

        with patch("agent.tools.rank_pages", side_effect=[Failure("retrieval_error", "synthetic retriever timeout"),
                                                         [(0, 3.0)]]):
            result, audit = self.run_question("Original question?", handler)
        first, later = [e for e in events_of(audit) if e["event"] == "tool_result" and e["name"] == "search"]
        self.assertFalse(first["outcome"]["ok"])
        self.assertEqual(first["outcome"]["error"]["code"], "retrieval_error")
        self.assertTrue(later["outcome"]["ok"])
        self.assertEqual(result["tool_counts"], {"search": 2, "read_page": 1, "store": 1, "call_reasoner": 1})
        self.assertEqual(result["stop_reason"], "reasoner_answerable")
        coverage = self.coverage(result, audit)
        self.assertEqual(coverage["initial_search_attempted"], 1)
        self.assertEqual(coverage["initial_search_succeeded"], 0)
        self.assertEqual(coverage["initial_search_all"], 0)
        self.assertEqual(coverage["first_search_all"], 1)
        self.assertEqual(coverage["searched_all"], 1)
