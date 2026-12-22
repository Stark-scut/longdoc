"""Controller metadata appended to the final real tool observation of a round."""
import json
from .tools import locator_actions


def page_ranges(pages):
    ranges = []
    for page in sorted(pages):
        if ranges and page == ranges[-1][1] + 1:
            ranges[-1][1] = page
        else:
            ranges.append([page, page])
    return ', '.join(str(start) if start == end else f'{start}-{end}' for start, end in ranges) or 'None'


def format_status(evidence, tools, config, completed_rounds, errors=(), *, terminal=False):
    limit = config['max_rounds']
    remaining = 0 if terminal else max(0, limit - completed_rounds)
    current = completed_rounds + 1 if remaining else completed_rounds
    reserved = config.get('reserve_store_round', False) or (config.get('late_store_round', False) and current >= limit - 2)
    decisions = max(0, remaining - int(reserved))
    last = tools.last_reason or {}
    encoded = lambda value: json.dumps(value, ensure_ascii=False)
    lines = [
        '<agent_status>',
        'Round Budget:',
        (f'- Current decision round: {current}/{limit}' if decisions or not reserved
         else '- Current decision round: None'),
        f'- Completed rounds: {completed_rounds}',
        f'- Remaining decision rounds (including current): {decisions}',
    ]
    if reserved and remaining:
        lines.append(f'- Last read_page round: {limit - 2}. Last Locator decision: {limit - 1}. '
                     f'Round {limit} is reserved for the controller to submit unreviewed stored evidence.')
        allowed = locator_actions(config, evidence, current)
        if allowed == ('read_page',):
            lines.append('- No pages read. Call read_page now on the best candidates.')
        elif allowed == ('store',):
            lines.append('- Only store is allowed. Select the most relevant already read pages now.')
        elif allowed:
            lines.append('- Only store and call_reasoner are allowed. Store any remaining relevant read pages now.')
        elif current == limit - 2:
            lines.append('- Last chance to read new pages. A new search alone leaves no time to inspect its results.')
    lines.extend([
        '', 'Document State:',
        f'- Total pages: {len(evidence.document.pages)}',
        f'- Valid page IDs: {page_ranges(evidence.document.pages)}',
        f'- Max pages per read_page call: {config["read_page_max"]}',
        f'- Read pages: {encoded(sorted(evidence.read_pages))}',
    ])
    if config.get('show_unread_candidates'):
        lines.append('- Top unread candidates (best rank per page): ' + encoded(tools.unread_candidates()))
    lines.extend([
        '', 'Evidence Memory:',
        f'- Memory version: {evidence.version}',
        f'- Stored pages: {encoded(sorted(evidence.pages))}',
        f'- Read but not stored pages: {encoded(sorted(evidence.read_pages - evidence.pages))}',
        '', 'Tool Statistics:',
        *(f'- {name}: {tools.counts[name]}' for name in ('search', 'read_page', 'store', 'call_reasoner')),
        '', 'Reasoner Feedback:',
        f'- Last result: {last.get("status", "None")}',
        f'- Last evaluated memory version: {last.get("evidence_version", "None")}',
        f'- Missing information: {encoded(last["missing"]) if "missing" in last else "None"}',
        '', 'Recent Errors:',
        *(f'- {encoded(error)}' for error in errors),
    ])
    if not errors:
        lines.append('- None')
    return '\n'.join([*lines, '</agent_status>'])


def append_status(message, status):
    # Keep image parts and the tool_call_id; never add a second tool observation.
    if isinstance(message['content'], list):
        message['content'].append({'type': 'text', 'text': '\n\n' + status})
    else:
        message['content'] += '\n\n' + status
