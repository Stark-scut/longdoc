"""CPU-only coverage for the controller's reserved final Reasoner round."""

import json

import httpx

from agent.loop import FINAL_REASONER_SOURCE, validate_history
from test_agent import Base, reply, role_of, tool
from test_agent_initial_search import events_of


class FinalReasonerContracts(Base):
    def test_controller_uses_round_fifteen_after_initial_search_and_locator(self):
        self.config.update(initial_search=True, controller_final_reasoner=True, max_rounds=15)
        actions = [('search', {'query': 'color'})] * 11 + [
            ('read_page', {'pages': [0]}), ('store', {'pages': [0]}),
        ]

        def handler(request):
            body = json.loads(request.content)
            if role_of(body) == 'reasoner':
                return httpx.Response(200, json=reply({'role': 'assistant', 'content':
                                                     '{"status":"answerable","answer":"red"}'}))
            step = sum(message['role'] == 'tool' for message in body['messages'])
            return httpx.Response(200, json=reply(tool(*actions[step], f'locator{step}'), 'tool_calls'))

        result, audit = self.run_agent(handler)
        self.assertEqual(result['rounds'], 15)
        self.assertEqual(result['raw_answer'], 'red')
        self.assertEqual(result['execution_status'], 'completed')
        self.assertEqual(result['controller_fallback_calls'], 1)
        self.assertEqual(result['evidence_pages'], [0])
        events = events_of(audit)
        requests = [e for e in events if e['event'] == 'llm_request']
        self.assertEqual([e['round'] for e in requests], list(range(2, 16)))
        self.assertEqual(audit.requests, {'locator': 13, 'reasoner': 1})
        self.assertEqual(requests[-1]['source'], FINAL_REASONER_SOURCE)
        history = events[-1]['messages']
        validate_history(history)
        function = history[-2]['tool_calls'][0]['function']
        self.assertEqual(function['name'], 'call_reasoner')
        self.assertEqual(json.loads(function['arguments']), {'scope': 'all'})

    def test_controller_skips_when_no_pages_were_stored(self):
        self.config.update(controller_final_reasoner=True, max_rounds=2)

        def handler(request):
            return httpx.Response(200, json=reply(tool('read_page', {'pages': [0]}, 'read'), 'tool_calls'))

        result, audit = self.run_agent(handler)
        self.assertEqual(result['rounds'], 2)
        self.assertEqual(result['stop_reason'], 'max_rounds')
        self.assertEqual(result['controller_fallback_calls'], 0)
        self.assertEqual(audit.requests, {'locator': 1})
        skipped, = (e for e in events_of(audit) if e['event'] == 'controller_fallback_skipped')
        self.assertEqual(skipped['reason'], 'empty_evidence')

    def test_controller_retries_only_after_evidence_memory_changes(self):
        for limit in (3, 5):
            with self.subTest(max_rounds=limit):
                self.config.update(controller_final_reasoner=True, max_rounds=limit)
                actions = [('read_page', {'pages': [0]}), ('store', {'pages': [0]}),
                           ('read_page', {'pages': [1]}), ('store', {'pages': [1]})]
                locator_calls = reasoner_calls = 0

                def handler(request):
                    nonlocal locator_calls, reasoner_calls
                    if role_of(json.loads(request.content)) == 'locator':
                        locator_calls += 1
                        message = tool(*actions[locator_calls - 1], f'locator{locator_calls}')
                        if locator_calls == 2:
                            message['tool_calls'] += tool('call_reasoner', {'scope': 'all'}, 'initial')['tool_calls']
                        return httpx.Response(200, json=reply(message, 'tool_calls'))
                    reasoner_calls += 1
                    payload = {'status': 'insufficient', 'missing': [{'missing_claim': 'Need page 1'}]}
                    if reasoner_calls == 2:
                        payload = {'status': 'answerable', 'answer': 'red'}
                    return httpx.Response(200, json=reply({'role': 'assistant', 'content': json.dumps(payload)}))

                result, audit = self.run_agent(handler)
                self.assertEqual(result['rounds'], limit)
                self.assertEqual(locator_calls, limit - 1)
                if limit == 3:
                    self.assertEqual(reasoner_calls, 1)
                    self.assertEqual(result['stop_reason'], 'max_rounds')
                    self.assertEqual(result['controller_fallback_calls'], 0)
                    skipped, = (e for e in events_of(audit) if e['event'] == 'controller_fallback_skipped')
                    self.assertEqual(skipped['reason'], 'evidence_already_reviewed')
                else:
                    self.assertEqual(reasoner_calls, 2)
                    self.assertEqual(result['stop_reason'], 'reasoner_answerable')
                    self.assertEqual(result['controller_fallback_calls'], 1)
                    self.assertEqual(result['evidence_pages'], [0, 1])
