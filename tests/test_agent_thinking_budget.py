"""CPU-only checks for the opt-in Locator thinking budget."""

import json
from unittest.mock import patch

import httpx

from agent.cli import configuration, parser
from agent.client import Client, Failure
from agent.config import locator_prompt_path
from agent.documents import select_cases
from agent.evaluation import prepare, verify
from agent.logging import Audit, atomic, read
from agent.tools import schemas
from evaluations.agent.replay_locator_tokens import capture, with_required_scope
from test_agent import Base, reply, tool


class ThinkingBudgetContracts(Base):
    def test_selected_locator_prompt_is_sent_and_frozen(self):
        cli = parser()
        self.assertEqual(configuration(cli.parse_args(["eval"]))["locator_prompt"], "locator.txt")
        name = "locator_v2.txt"
        self.config["locator_prompt"] = configuration(cli.parse_args(["eval", "--locator-prompt", name]))["locator_prompt"]
        self.config["max_rounds"] = 1
        selected = locator_prompt_path(name).read_text(encoding="utf-8")

        def handler(request):
            prompt = json.loads(request.content)["messages"][0]["content"]
            self.assertTrue(prompt.startswith(selected + "\nDocument outline:\n"))
            self.assertIn("<agent_status>", prompt)
            return httpx.Response(200, json=reply(tool("search", {"query": "test"}, "call"), "tool_calls"))

        result, audit = self.run_agent(handler)
        self.assertEqual(result["stop_reason"], "max_rounds")
        self.assertEqual(audit.requests["locator"], 1)

        output = self.root / "locator_v2"
        frozen = prepare(output, self.config, select_cases(self.config["samples"], "0"))
        self.assertEqual(frozen["config"]["locator_prompt"], name)
        self.assertEqual((output / "snapshot/agent/prompts" / name).read_text(encoding="utf-8"), selected)
        for invalid in ("../reasoner.txt", "missing_locator.txt"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                configuration(cli.parse_args(["eval", "--locator-prompt", invalid]))

    def test_cli_config_and_validation(self):
        p = parser()
        budget = "locator_thinking_token_budget"
        self.assertIsNone(configuration(p.parse_args(["eval"]))[budget])
        path = self.root / "config.json"
        atomic(path, {budget: 2048})
        self.assertEqual(configuration(p.parse_args(["eval", "--config", str(path)]))[budget], 2048)
        config = configuration(p.parse_args(["eval", "--config", str(path), "--locator-thinking-token-budget", "4096"]))
        self.assertEqual(config[budget], 4096)
        self.assertEqual(config["roles"]["locator"]["max_tokens"], 8192)
        for args in (["--no-thinking", "--locator-thinking-token-budget", "2048"],
                     ["--locator-thinking-token-budget", "8192"], ["--locator-thinking-token-budget", "-1"],
                     ["--locator-thinking-token-budget", "2048", "--locator-max-tokens", "1024"]):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, budget):
                configuration(p.parse_args(["eval", *args]))
        atomic(path, {budget: True})
        with self.assertRaisesRegex(ValueError, budget):
            configuration(p.parse_args(["eval", "--config", str(path)]))

    def test_budget_changes_only_locator_http_body_and_is_audited(self):
        captured = []

        def handler(request):
            body = json.loads(request.content)
            captured.append(body)
            if "tools" in body:
                return httpx.Response(200, json=reply(tool("search", {"query": "test"}, "call"), "tool_calls"))
            return httpx.Response(200, json=reply({"role": "assistant", "content": "test"}))

        audit = Audit(self.root / "trace.jsonl")
        client = Client(self.config, audit, httpx.MockTransport(handler))
        messages = [{"role": "user", "content": "Test"}]
        try:
            for budget in (None, 0, 2048, 4096):
                self.config["locator_thinking_token_budget"] = budget
                for role in ("locator", "reasoner", "extractor"):
                    result = client.complete(role, messages, tools=schemas(3) if role == "locator" else None)
                    if role == "locator":
                        self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")
        finally:
            client.close()

        locator, reasoner, extractor = captured[:3]
        self.assertNotIn("thinking_token_budget", locator)
        self.assertEqual(locator["max_tokens"], 8192)
        self.assertTrue(locator["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(locator["tool_choice"], "required")
        for pos, budget in enumerate((0, 2048, 4096), start=1):
            self.assertEqual(captured[3 * pos], {**locator, "thinking_token_budget": budget})
            self.assertEqual(captured[3 * pos + 1:3 * pos + 3], [reasoner, extractor])
        requests = [e["body"] for e in map(json.loads, audit.path.read_text().splitlines())
                    if e["event"] == "llm_request"]
        self.assertEqual(requests, captured)

    def test_locator_length_finish_remains_terminal_with_budget(self):
        self.config["locator_thinking_token_budget"] = 2048

        def handler(request):
            return httpx.Response(200, json=reply(tool("call_reasoner", {"scope": "all"}, "partial"), "length"))

        result, audit = self.run_agent(handler)
        self.assertEqual(result["stop_reason"], "output_truncated")
        self.assertEqual(result["tool_calls"], 0)
        self.assertEqual(audit.requests, {"locator": 1})

    def test_snapshot_records_budget_and_legacy_config_can_resume(self):
        cases = select_cases(self.config["samples"], "0")
        legacy = dict(self.config)
        legacy.pop("locator_thinking_token_budget")
        legacy.pop("locator_prompt", None)
        old_dir = self.root / "old"
        old = prepare(old_dir, legacy, cases)
        verify(old_dir, old, self.config)
        enabled = {**self.config, "locator_thinking_token_budget": 2048}
        with self.assertRaises(ValueError):
            verify(old_dir, old, enabled)
        new_dir = self.root / "new"
        prepare(new_dir, enabled, cases)
        saved = read(new_dir / "run_config.json")
        self.assertEqual(saved["config"]["locator_thinking_token_budget"], 2048)
        self.assertIn("agent/client.py", saved["snapshot_files"])

    def test_scope_replay_updates_only_the_copied_tool_protocol(self):
        tools = schemas(3)
        tools[-1]["function"].update(description="Legacy", parameters={
            "type": "object", "properties": {}, "required": [], "additionalProperties": False,
        })
        instructions = "call_reasoner with {}"
        body = {
            "tools": tools, "max_tokens": 8192, "thinking_token_budget": 2048,
            "tool_choice": "required", "parallel_tool_calls": True,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": instructions},
                {"role": "user", "content": "Controller protocol correction: " + instructions},
                tool("call_reasoner", {}, "reason"),
                {"role": "tool", "tool_call_id": "reason", "content": "insufficient"},
            ],
        }
        original = json.loads(json.dumps(body))
        scoped = with_required_scope(body)
        self.assertEqual(body, original)
        self.assertEqual(scoped["tools"], schemas(3))
        self.assertEqual(scoped["messages"][0]["content"], 'call_reasoner with {"scope":"all"}')
        self.assertEqual(scoped["messages"][1], original["messages"][1])
        self.assertEqual(scoped["messages"][2]["content"],
                         'Controller protocol correction: call_reasoner with {"scope":"all"}')
        call = scoped["messages"][3]["tool_calls"][0]
        self.assertEqual(json.loads(call["function"]["arguments"]), {"scope": "all"})
        self.assertEqual(call["id"], "reason")
        self.assertEqual(scoped["messages"][4], original["messages"][4])
        self.assertEqual({**scoped, "messages": body["messages"], "tools": body["tools"]}, body)

    def test_token_replay_metrics_distinguish_closed_and_truncated_calls(self):
        prefix = "</think><tool_call>\n<function=call_reasoner>\n"
        complete = prefix + "<parameter=scope>\nall\n</parameter>\n</function>\n</tool_call>"
        for finish, raw, args, valid, dispatch in (
            ("tool_calls", complete, {"scope": "all"}, True, "ready"),
            ("length", prefix + " " * 5, {}, False, "output_truncated"),
        ):
            with self.subTest(finish=finish):
                body = {"messages": [{"role": "user", "content": "Test"}], "tool_choice": "required"}
                tokenizer = type("CharacterTokenizer", (), {
                    "decode": staticmethod(lambda ids, *, skip_special_tokens: "".join(map(chr, ids))),
                })()
                response = reply(tool("call_reasoner", args, "reason"), finish)
                response["choices"][0]["token_ids"] = list(map(ord, raw))
                response["usage"]["completion_tokens"] = len(raw)

                def handler(request):
                    self.assertEqual(json.loads(request.content), {**body, "return_token_ids": True})
                    return httpx.Response(200, json=response)

                directory = self.root / finish
                mock_client = httpx.Client(transport=httpx.MockTransport(handler))
                with patch("evaluations.agent.replay_locator_tokens.httpx.Client", return_value=mock_client):
                    result = capture("http://model/v1/chat/completions", directory, {"timeout": 600},
                                     body, {"protocol": "scope", "memory_pages": [0]}, tokenizer)
                self.assertEqual((directory / "generated.txt").read_text(), raw)
                self.assertEqual(result["all_tool_blocks_closed"], finish == "tool_calls")
                # The open tool block contributes one newline before the five spaces.
                self.assertEqual(result["trailing_whitespace_tokens"], 0 if finish == "tool_calls" else 6)
                self.assertEqual(result["reasoner_arguments_valid"], valid)
                self.assertEqual(result["reasoner_dispatch"], dispatch)
