"""Test the full Agent's Reasoner v5c / Extract v3 protocol without a GPU."""
import json

import httpx

from agent.cli import parser, configuration
from agent.client import Client
from agent.logging import Audit
from agent.loop import Agent
from agent.reasoner import V5C_PROMPT
from agent.scoring import RAW_PROTOCOL_ROUTE, score
from test_agent import Base, reply, tool


class V5cContracts(Base):
    def test_final_round_and_extraction(self):
        cfg = configuration(parser().parse_args(["eval", "--reasoner-v5c"]))
        self.assertTrue(cfg["reasoner_v5c"])
        self.config.update(reasoner_v5c=True, controller_final_reasoner=True, max_rounds=3)
        for fallback in (False, True):
            actions = iter([tool("read_page", {"pages": [0]}, "read"),
                            tool("store", {"pages": [0]}, "store")])
            def handler(request):
                body = json.loads(request.content)
                messages = body["messages"]
                if body.get("tools"):
                    return httpx.Response(200, json=reply(next(actions), "tool_calls"))
                if messages[0]["role"] == "system":
                    self.assertEqual(messages[0]["content"], V5C_PROMPT.read_text())
                    self.assertIn("page_index=0", json.dumps(messages[1]["content"]))
                    text = "red and white" if fallback else json.dumps(
                        dict(analysis="Two colors", status="answerable", answer=["red", "white"]))
                else:
                    candidate = "NONE" if fallback else '["red", "white"]'
                    supporting = "red and white" if fallback else "Two colors"
                    prompt = V5C_PROMPT.with_name("extract_v3.txt").read_text().rstrip()
                    expected = (f"{prompt}\n\nQuestion: Which colors?\nCandidate_answer: {candidate}"
                                f"\nSupporting_analysis: {supporting}")
                    self.assertEqual(messages, [{"role": "user", "content": expected}])
                    text = 'Extracted answer: ["red", "white"]\nAnswer format: List'
                return httpx.Response(200, json=reply({"role": "assistant", "content": text}))

            audit = Audit(self.root / f"v5c_{fallback}.jsonl")
            client = Client(self.config, audit, httpx.MockTransport(handler))
            try:
                result = Agent(self.documents["doc"], client, audit, self.config).run("Which colors?")
                score(result, dict(question="Which colors?", answer=["red", "white"], answer_format="List"), client)
            finally:
                client.close()
            self.assertEqual(result["controller_fallback_calls"], 1)
            self.assertEqual(result["scoring_route"], RAW_PROTOCOL_ROUTE if fallback else "candidate_first")
            self.assertEqual(result["score"], 1)
