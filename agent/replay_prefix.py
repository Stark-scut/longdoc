"""Recover a v5c history at the boundary after round 12, without model calls."""
import copy
import json
from pathlib import Path
import time

from .evidence import EvidenceMemory
from .logging import Assets, fingerprint, read, sha
from .loop import Agent, validate_history
from .status import append_status, format_status
from .tools import Tools, schemas

def load_prefix(root, index, question):
    folder=Path(root)/'samples'/f'sample_{index:04d}'
    result=read(folder/'result.json')
    path=Path(result['agent_trace'])
    if path.parent!=folder or result['sample_index']!=index or result['question']!=question:
        raise ValueError('Wrong baseline sample')
    events=[]
    with path.open() as f:
        for line in f:
            event=json.loads(line)
            if event.get('round',0)>12:
                if (event.get('round'),event['event'],event.get('role'))!=(13,'llm_request','locator'):
                    raise ValueError('Expected a baseline round 13 Locator request')
                if events[-1]['event']!='history_checkpoint' or events[-1]['round']!=12:
                    raise ValueError('Missing round 12 checkpoint')
                if event['body']['messages']!=events[-1]['messages']:
                    raise ValueError('Checkpoint does not match original request')
                return path,events,event
            events.append(event)
    raise ValueError('No valid round 13 boundary in the selected agent_trace')

def restore(agent,question,path,events,request):
    memory=EvidenceMemory(agent.document)
    tools=Tools(question,memory,agent.client,agent.audit,agent.config)
    errors=[]
    corrections=[]
    corrected_rounds=set()
    drafts=[]
    last_status=None
    for e in events:
        kind=e['event']
        if kind=='protocol_correction':
            corrections.append(e)
        elif kind=='llm_request' and e['source']=='controller_correction' and e['role']=='locator':
            corrected_rounds.add(e['round'])
        elif kind=='llm_response' and e['role']=='locator':
            choice=e['response']['choices'][0]
            if not choice['message'].get('tool_calls'):
                drafts.append(dict(round=e['round'],content=choice['message'].get('content'),
                                   finish_reason=choice['finish_reason']))
        elif kind=='agent_status' and e['round']==12:
            last_status=e['text']
        elif kind=='tool_result':
            result=e['outcome']
            code=result.get('error',{}).get('code')
            if code not in ('dependency_failed','session_terminated'):
                tools.count+=1
                tools.counts[e['name']]+=1
            if not result['ok']:
                if e['round']==12:
                    errors.append(dict(tool=e['name'],**result['error']))
            elif e['name']=='read_page':
                memory.read_pages.update(result['result']['pages'])
            elif e['name']=='store':
                ids=result['result']['added_pages']+result['result']['already_stored_pages']
                if memory.store(ids)!=result['result']:
                    raise ValueError('Store replay mismatch')
            elif e['name']=='call_reasoner':
                tools.last_reason=result['result']
            if sorted(memory.pages)!=result['evidence_pages'] or memory.version!=result['evidence_version']:
                raise ValueError('Evidence history mismatch')
    messages=copy.deepcopy(events[-1]['messages'])
    validate_history(messages)
    pending=bool(corrections and corrections[-1]['round']==12)
    correction=corrections[-1]['next_tool_choice'] if pending else None
    base=agent.client.request_body('locator',messages,schemas(agent.config['read_page_max']),tool_choice=correction)
    if base!=request['body'] or (request['source']=='controller_correction')!=pending:
        raise ValueError('Reconstructed baseline request differs')
    if not pending:
        expected=format_status(memory,tools,dict(agent.config,late_store_round=False),12,errors)
        if expected!=last_status:
            raise ValueError('Reconstructed status differs from baseline')
    if agent.config.get('late_store_round'):
        last=messages[-1]
        if not pending:
            # Rebuild the last observation without serializing its images or duplicating a tool turn.
            raw=next(e['message'] for e in reversed(events) if e['event']=='tool_result')
            check=copy.deepcopy(raw)
            append_status(check,last_status)
            if check!=last:
                raise ValueError('Raw observation does not match status-bearing message')
            messages[-1]=copy.deepcopy(raw)
        append_status(messages[-1],format_status(memory,tools,agent.config,12,errors))
    assets=path.parents[2]/'assets'
    if not assets.is_dir():
        raise ValueError("Missing source asset inventory")
    messages=Assets(assets).unpack(messages)
    state=dict(corrections=len(corrections),correction_rounds=len(corrected_rounds),locator_drafts=drafts,
               next_choice=correction,correcting_next=pending)
    return messages,tools,state

def replay_session(agent, question, index):
    source=agent.config['baseline_prefix']
    path,events,request=load_prefix(source['root'],index,question)
    if sha(path)!=source['hashes'][str(index)]:
        raise ValueError("The selected baseline trace has changed")
    messages,tools,state=restore(agent,question,path,events,request)
    agent.audit.emit('prefix_restored',baseline_trace=str(path),request_hash=fingerprint(request['body']),
                     completed_rounds=12,tool_counts=dict(tools.counts),read_pages=sorted(tools.evidence.read_pages),
                     evidence_pages=sorted(tools.evidence.pages),version=tools.evidence.version,
                     previous_result=tools.last_reason,correction_state=state,baseline_elapsed=request['elapsed_seconds'])
    agent.client.deadline=time.monotonic()+agent.config['wall_seconds']-request['elapsed_seconds']
    return agent.continue_session(messages,tools,12,**state)
