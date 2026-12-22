"""The late guard is invisible through decision 12, even given identical model drafts."""
import copy
import json
import httpx
from agent.config import validate
from test_agent import Base, reply, tool
from test_agent_initial_search import events_of
from test_agent_status import status_of

class LateLocator(Base):
    def setUp(self):
        super().setUp()
        self.config.update(max_rounds=15,initial_search=True,controller_final_reasoner=True,
                           locator_prompt='locator_v2.txt',locator_thinking_token_budget=4096)
    def play(self,late,steps):
        self.config['late_store_round']=late
        bodies=[]
        def handle(req):
            body=json.loads(req.content)
            if not body.get('tools'):
                return httpx.Response(200,json=reply({'role':'assistant','content':'{"status":"answerable","answer":"red"}'}))
            n=len(bodies)
            bodies.append(copy.deepcopy(body))
            if steps[n] is None:
                return httpx.Response(200,json=reply({'role':'assistant','content':'draft'}))
            return httpx.Response(200,json=reply(tool(*steps[n],f'call{n}'),'tool_calls'))
        result,audit=self.run_agent(handle)
        return bodies,result,events_of(audit)

    def test_equal_through_12_then_only_current_status_changes(self):
        read=('read_page',{'pages':[0,1]})
        steps=[read]+[('search',{'query':'color'})]*10+[read,('store',{'pages':[0]})]
        base,_,_=self.play(False,steps)
        c,result,_=self.play(True,steps)
        self.assertEqual(base[:11],c[:11])
        self.assertEqual(len(c),13)
        self.assertIn('Last chance',status_of(c[11]['messages'][-1]))
        self.assertEqual(base[11]['messages'][:-1],c[11]['messages'][:-1])
        self.assertEqual(base[11]['tools'],c[11]['tools'])
        self.assertEqual(c[12]['tool_choice']['function']['name'],'store')
        self.assertEqual(result['evidence_pages'],[0])
        self.assertEqual(result['rounds'],15)
        self.assertEqual(result['controller_fallback_calls'],1)

    def test_no_read_and_failed_forced_read(self):
        c,result,events=self.play(True,[('search',{'query':'blue'})]*11+[('read_page',{'pages':[999]})])
        self.assertEqual(c[-1]['tool_choice']['function']['name'],'read_page')
        self.assertEqual(len(c),12)
        self.assertTrue(any(e.get('reason')=='no_successful_read' for e in events))
        self.assertEqual(result['evidence_pages'],[])
        self.assertFalse(result['controller_fallback_calls'])

    def test_late_correction_and_round14_forbidden_tool(self):
        c,result,events=self.play(True,[('read_page',{'pages':[0]}),('store',{'pages':[0]})]+
                                 [('search',{'query':'color'})]*8+[None,('store',{'pages':[0]}),
                                  ('read_page',{'pages':[1]})])
        self.assertEqual(c[11]['messages'][-1]['role'],'user')
        self.assertIn('Last chance',c[11]['messages'][-1]['content'])
        self.assertEqual([s['function']['name'] for s in c[-1]['tools']],['store','call_reasoner'])
        self.assertEqual(result['read_pages'],[0])
        self.assertTrue(any(e.get('outcome',{}).get('error',{}).get('code')=='round_restriction' for e in events))
        self.assertEqual(result['rounds'],15)

    def test_early_stop_and_incompatible_options(self):
        _,r,_=self.play(True,[('read_page',{'pages':[1]}),('store',{'pages':[1]}),('call_reasoner',{'scope':'all'})])
        self.assertEqual(r['rounds'],4)
        for opts in (dict(reserve_store_round=True),dict(controller_final_reasoner=False),
                     dict(show_unread_candidates=True),dict(max_rounds=14),dict(initial_search=False)):
            with self.assertRaises(ValueError):
                validate({**self.config,**opts})
