"""No-network replay of the frozen prefix and byte-content checks on image references."""
from collections import Counter
import copy
import mimetypes
from pathlib import Path
import traceback
from unittest.mock import patch

from agent.client import Client
from agent.documents import Documents, select_cases
from agent.evaluation import verify
from agent.logging import read, sha, fingerprint, atomic, ImageURL
from agent.loop import Agent
from agent.replay_prefix import restore, load_prefix
from .compare_locator_v2 import verify_cohort

R=Path(__file__).resolve().parents[2]
HIST=R/'output/agent'
BASE=HIST/'cn5_col3_agent4_locator_v2_reasoner_v5c_extract_v3_c24'
OUT=R/'output/cn5_p0_20261215/agent'
IDS=read(HIST/'locator_ab_v5c_analysis/replay_ids.json')['baseline_reached_r13']

def pack(value):
    if isinstance(value,dict):
        return {k:pack(v) for k,v in value.items()}
    if isinstance(value,list):
        return [pack(v) for v in value]
    if isinstance(value,ImageURL):
        src=value.source
        return 'asset://'+src['sha256']+mimetypes.guess_extension(src['mime'])
    return value

class Boundary(Exception):
    pass

class Recorded(Client):
    """In offline checks only, supply the actual logged generations for rounds 2–12."""
    def __init__(self,config,events):
        self.config=config
        self.audit=self
        self.context={}
        self.requests=iter(e for e in events if e['event']=='llm_request')
        self.responses={e['request_id']:e['response'] for e in events if e['event']=='llm_response'}
        self.rankings=iter(e['outcome']['result'] for e in events if e['event']=='tool_result'
                           and e['name']=='search' and e['outcome']['ok'])
        self.checked=Counter()
    def emit(self,*args,**kwargs):
        pass
    def rank(self,*args):
        return [(hit['page'],hit['score']) for hit in next(self.rankings)]
    def complete(self,role,messages,tools=None,*,tool_choice=None,allow_truncated=False):
        body=pack(self.request_body(role,messages,tools,tool_choice=tool_choice))
        if self.context['round']==13:
            self.boundary=body
            raise Boundary()
        expected=next(self.requests)
        if (expected['role'],expected['round'],expected['body'])!=(role,self.context['round'],body):
            raise AssertionError((expected['round'],role,'request changed',fingerprint(expected['body']),fingerprint(body)))
        self.checked[role]+=1
        return self.responses[expected['request_id']]

def check(index,case,document,config):
    path,events,request=load_prefix(BASE,index,case['question'])
    row=dict(sha256=sha(path),trace=str(path),sample_index=index)
    for c in (False,True):
        branch=dict(config,late_store_round=c)
        client=Recorded(branch,events)
        agent=Agent(document,client,client,branch)
        with patch('agent.tools.rank_pages',client.rank):
            try:
                agent.run(case['question'])
            except Boundary:
                pass
            else:
                raise AssertionError('Original prefix did not reach round 13')
        assert next(client.requests,None) is None and next(client.rankings,None) is None
        if not c:
            assert client.boundary==request['body']
        else:
            assert client.boundary['messages'][:-1]==request['body']['messages'][:-1]
            assert client.boundary['messages'][-1]!=request['body']['messages'][-1]
        from_scratch=client.boundary
        messages,tools,state=restore(agent,case['question'],path,events,request)
        try:
            agent.continue_session(messages,tools,12,**state)
        except Boundary:
            pass
        else:
            raise AssertionError('Restored history did not issue round 13')
        expected=client.boundary
        assert expected['messages']==pack(messages)
        if not c:
            assert expected==request['body']
        else:
            # Compare independently driven round 13 with restored round 13, including tool choices.
            assert expected==from_scratch
        row['C' if c else 'baseline']=fingerprint(expected)
        row['checked']=dict(client.checked)
        row['read']=sorted(tools.evidence.read_pages)
        row['version']=tools.evidence.version
        row['corrections']=state['corrections']
    return row

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    run=read(BASE/'run_config.json')
    verify(BASE,run)
    config=run['config']
    for f in ('locator_v2.txt','reasoner_v5c.txt','extract_v3.txt'):
        rel='agent/prompts/'+f
        assert sha(R/rel)==run['snapshot_files'][rel]
    cases=select_cases(config['samples'],answerable_only=True)
    verify_cohort(cases)
    assert cases==read(BASE/'snapshot/inputs/cases.json') and len(set(IDS))==len(IDS)==98
    selected={r['_sample_index']:r for r in cases if r['_sample_index'] in IDS}
    docs=Documents(dict(config,blocks=str(BASE/'snapshot/inputs/blocks.jsonl'),
                        captions=str(BASE/'snapshot/inputs/captions.jsonl')),
                   [r['doc_id'] for r in selected.values()],max_cached=4)
    rows={}
    errors={}
    for i,c in selected.items():
        try:
            rows[i]=check(i,c,docs[c['doc_id']],config)
        except Exception as e:
            errors[i]=traceback.format_exc()
            print(i,errors[i])
        if (len(rows)+len(errors))%10==0:
            print(len(rows),'validated,',len(errors),'errors')
    obj=dict(source=run['fingerprint'],cohort=len(cases),rows=rows,errors=errors,
             requests_per_policy=dict(sum((Counter(r['checked']) for r in rows.values()),Counter())))
    atomic(OUT/'prefix_check.json',obj)
    print('Total',len(rows),obj['requests_per_policy'])
    if errors or len(rows)!=98:
        raise SystemExit(1)
if __name__=='__main__':
    main()
