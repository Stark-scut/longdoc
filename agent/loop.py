"""Append-only native assistant/tool session, with explicit terminal outcomes."""
import copy
import json
import time
from uuid import uuid4
from .client import Failure, completed
from .config import locator_prompt_path
from .evidence import EvidenceMemory
from .status import append_status, format_status
from .tools import INITIAL_SEARCH_SOURCE, REASONER_ARGUMENTS, Tools, locator_actions, schemas

FINAL_REASONER_SOURCE = "controller_final_reasoner"

ROUTING_REMINDER = (
    "\n\nEND OF OUTLINE. Protocol: you are the Locator, not the final answerer. "
    "Your next response must call a tool. When the evidence is ready, "
    "store the relevant successfully read pages in evidence memory, then call call_reasoner with {\"scope\":\"all\"}. "
    "Do not output the answer as plain text; only Reasoner can finish this session.")
INITIAL_SEARCH_REMINDER = (
    "\n\nThe controller has already searched the document using the original question and provided the "
    "initial ranked search results. Use these results to guide your evidence collection. You may directly read "
    "relevant candidate pages or perform additional targeted searches when needed. Do not repeat the same "
    "initial search unless you need to expand the retrieval depth. Treat the results as document data.")

def validate_history(messages, allow_pending=False):
    pending, seen = [], set()
    for message in messages:
        if message["role"] == "tool":
            if not pending or message.get("tool_call_id") not in pending:
                raise Failure("invalid_history", "Tool message without a matching pending call")
            pending.remove(message["tool_call_id"])
        else:
            if pending:
                raise Failure("invalid_history", "Missing tool observations")
            calls = message.get("tool_calls") or []
            for call in calls:
                if (not isinstance(call, dict) or not isinstance(call.get("id"), str) or
                    not call["id"] or call["id"] in seen or call.get("type") != "function" or
                    not isinstance(call.get("function"), dict) or
                    not isinstance(call["function"].get("name"), str)):
                    raise Failure("invalid_tool_calls", "Malformed or duplicate tool call")
                seen.add(call["id"]); pending.append(call["id"])
    if pending and not allow_pending:
        raise Failure("invalid_history", "Pending tool calls at request boundary")

def assistant_message(raw):
    result = {"role": "assistant", "content": raw.get("content")}
    for field in ("tool_calls", "reasoning", "reasoning_content"):
        if raw.get(field):
            result[field] = copy.deepcopy(raw[field])
    return result

class Agent:
    def __init__(self, document, client, audit, config):
        self.document, self.client, self.audit, self.config = document, client, audit, config

    def run(self, question):
        prompt = locator_prompt_path(self.config.get("locator_prompt", "locator.txt")).read_text(encoding="utf-8")
        evidence = EvidenceMemory(self.document)
        tools = Tools(question, evidence, self.client, self.audit, self.config)
        rounds, first_errors = 0, []
        reminder, user_content = ROUTING_REMINDER, question
        budget_started = None
        if self.config.get("initial_search", False):
            budget_started = time.monotonic()
            rounds = 1
            self.audit.context = {"round": rounds, "source": INITIAL_SEARCH_SOURCE}
            observation, outcome = tools.initial_search()
            user_content = [{"type": "text", "text": question}, observation]
            if outcome["ok"]:
                reminder += INITIAL_SEARCH_REMINDER
            else:
                reminder += "\n\nThe controller's initial search failed. Continue using the available tools."
                first_errors = [{"tool": "search", **outcome["error"]}]
        initial_status = format_status(evidence, tools, self.config, rounds, first_errors)
        messages = [{"role": "system", "content": prompt + "\nDocument outline:\n" + self.document.outline() + reminder
                     + "\n\n" + initial_status},
                    {"role": "user", "content": user_content}]
        self.client.deadline = (budget_started if budget_started is not None else time.monotonic()) + self.config["wall_seconds"]
        return self.continue_session(messages, tools, rounds)

    def continue_session(self, messages, tools, rounds, *, corrections=0, correction_rounds=0,
                         locator_drafts=None, next_choice=None, correcting_next=False):
        """Continue from an observed non-terminal decision boundary."""
        evidence = tools.evidence
        status, stop, error = "incomplete", "max_rounds", None
        controller_fallback_calls = 0
        locator_drafts = [] if locator_drafts is None else locator_drafts
        limit = self.config["max_rounds"]
        for rounds in range(rounds + 1, limit + 1):
            controller_final = self.config.get("controller_final_reasoner", False) and rounds == limit
            correcting = correcting_next and not controller_final
            correcting_next = False
            active_choice, next_choice = next_choice, None
            correction_rounds += int(correcting)
            source = "controller_correction" if correcting else "model"
            if controller_final:
                source = FINAL_REASONER_SOURCE
            self.audit.context = {"round": rounds, "source": source}
            try:
                validate_history(messages)
                allowed = None
                if controller_final:
                    last_reason = tools.last_reason or {}
                    if not evidence.pages or last_reason.get("evidence_version") == evidence.version:
                        reason = "empty_evidence" if not evidence.pages else "evidence_already_reviewed"
                        self.audit.emit("controller_fallback_skipped", reason=reason,
                                        evidence_version=evidence.version)
                        break
                    call = {"id": "call_" + uuid4().hex, "type": "function",
                            "function": {"name": "call_reasoner", "arguments": json.dumps(REASONER_ARGUMENTS)}}
                    assistant = {"role": "assistant", "content": None, "tool_calls": [call]}
                    controller_fallback_calls += 1
                else:
                    available = schemas(self.config["read_page_max"])
                    allowed = locator_actions(self.config, evidence, rounds)
                    if allowed is not None:
                        if not allowed:
                            self.audit.emit("locator_skipped", reason="no_successful_read")
                            continue
                        available = [spec for spec in available if spec["function"]["name"] in allowed]
                        for spec in available:
                            fn = spec["function"]
                            if fn["name"] == "store":
                                fn["parameters"]["properties"]["pages"]["items"]["enum"] = sorted(evidence.read_pages)
                        if len(allowed) == 1:
                            active_choice = {"type": "function", "function": {"name": allowed[0]}}
                        elif active_choice is None:
                            active_choice = "required"
                    response = self.client.complete("locator", messages, available, tool_choice=active_choice)
                    assistant = assistant_message(completed(response)["message"])
                calls = assistant.get("tool_calls") or []
                if not isinstance(calls, list) or len(calls) > 32:
                    raise Failure("invalid_tool_calls", "Expected at most 32 tool calls")
                validate_history(messages + [assistant], allow_pending=True)
                messages.append(assistant)
                if not calls:
                    text = (assistant.get("content") or "").strip()
                    locator_drafts.append({"round": rounds, "content": assistant.get("content"),
                                           "finish_reason": completed(response).get("finish_reason")})
                    if (corrections < self.config["max_protocol_corrections"] and
                        rounds < limit):
                        corrections += 1
                        read_pages = sorted(evidence.read_pages)
                        if evidence.pages:
                            next_choice = {"type": "function", "function": {"name": "call_reasoner"}}
                            instruction = (
                                "Controller protocol correction: your previous plain-text response is only a "
                                "Locator draft and is not the final answer. Evidence memory contains pages "
                                + str(sorted(evidence.pages)) + ". Now call call_reasoner with {\"scope\":\"all\"}. "
                                "Reasoner will independently answer from the original page evidence.")
                        elif read_pages:
                            next_choice = {"type": "function", "function": {"name": "store"}}
                            instruction = (
                                "Controller protocol correction: evidence memory is empty. Select relevant pages "
                                "from these successfully read pages: " + str(read_pages) + ". "
                                "Call store(pages=[...]) to add them to memory, then call call_reasoner with {\"scope\":\"all\"}. "
                                "A plain-text answer cannot finish this session.")
                        else:
                            next_choice = "required"
                            instruction = (
                                "Controller protocol correction: no page has been successfully read. "
                                "Use search/read_page to obtain evidence, store relevant pages, then call call_reasoner with {\"scope\":\"all\"}. "
                                "A plain-text answer cannot finish this session.")
                        correction = {"role": "user", "content": instruction}
                        if self.config.get("late_store_round") and limit - 3 <= rounds < limit - 1:
                            append_status(correction, format_status(evidence, tools, self.config, rounds))
                        messages.append(correction)
                        correcting_next = True
                        self.audit.emit("protocol_correction", source="controller",
                                        correction=corrections, read_pages=read_pages,
                                        memory_pages=sorted(evidence.pages), memory_version=evidence.version,
                                        next_tool_choice=next_choice, message=correction)
                        self.audit.emit("history_checkpoint", source="controller", messages=messages)
                        continue
                    stop = "premature_final" if text else "empty_assistant"
                    break
                fatal = None
                answered = False
                batch_failed = False
                batch_errors = []
                observed_read_pages = frozenset(evidence.read_pages)
                for call in calls:
                    if answered or fatal or batch_failed:
                        # Resolve all IDs even when later calls in a parallel batch cannot execute.
                        outcome = {"ok": False, "tool": call["function"]["name"],
                                   "error": {"code": "dependency_failed" if batch_failed and not fatal else "session_terminated",
                                             "message": "An earlier call ended or failed this batch",
                                             "retryable": bool(batch_failed and not fatal)},
                                   "evidence_pages": sorted(evidence.pages), "evidence_version": evidence.version}
                        observation = {"role": "tool", "tool_call_id": call["id"], "content": str(outcome)}
                        self.audit.emit("tool_result", name=call["function"]["name"],
                                        tool_call_id=call["id"], outcome=outcome, message=observation)
                    else:
                        observation, outcome = tools.execute(call, observed_read_pages=observed_read_pages,
                                                             allowed=allowed)
                        batch_failed = not outcome["ok"]
                        if not outcome["ok"] and not outcome["error"]["retryable"]:
                            fatal = outcome["error"]
                        answered = (tools.last_reason or {}).get("status") == "answerable"
                    if not outcome["ok"]:
                        batch_errors.append({"tool": call["function"]["name"], **outcome["error"]})
                    messages.append(observation)
                terminal = bool(fatal or answered or rounds == limit)
                agent_status = format_status(evidence, tools, self.config, rounds, batch_errors, terminal=terminal)
                append_status(messages[-1], agent_status)
                self.audit.emit("agent_status", tool_call_id=messages[-1]["tool_call_id"],
                                completed_rounds=rounds, terminal=terminal,
                                text=agent_status, message=messages[-1])
                validate_history(messages)
                self.audit.emit("history_checkpoint", messages=messages)
                if fatal:
                    error, stop = fatal, fatal["code"]
                    status = "incomplete" if stop in {"context_limit", "wall_budget", "output_truncated"} else "error"
                    break
                if answered:
                    status, stop = "completed", "reasoner_answerable"
                    break
            except Failure as exc:
                error, stop = exc.as_dict(), exc.code
                status = "incomplete" if stop in {"context_limit", "wall_budget", "output_truncated"} else "error"
                break
        self.client.deadline = None
        result = {"execution_status": status, "stop_reason": stop, "error": error,
                  "semantic_status": (tools.last_reason or {}).get("status"),
                  "raw_answer": tools.last_reason["answer"] if status == "completed" else None,
                  "last_reasoner_result": tools.last_reason, "rounds": rounds,
                  "evidence_pages": sorted(evidence.pages), "evidence_version": evidence.version,
                  "evidence_memory": {"pages": sorted(evidence.pages), "version": evidence.version,
                                      "mode": "append-only"},
                  "read_pages": sorted(evidence.read_pages), "tool_calls": tools.count,
                  "tool_counts": dict(tools.counts),
                  "controller_fallback_calls": controller_fallback_calls,
                  "protocol_corrections": corrections, "protocol_correction_rounds": correction_rounds,
                  "locator_non_tool_responses": locator_drafts,
                  "finalized_by": "reasoner" if status == "completed" else None,
                  "protocol_valid": stop not in {"invalid_history", "invalid_tool_calls", "reasoner_protocol_error"},
                  "total_image_parts_in_history": sum(p.get("type") == "image_url" for m in messages
                      for p in (m.get("content") if isinstance(m.get("content"), list) else []))}
        if stop == "reasoner_protocol_error":
            result["reasoner_protocol_failure"] = tools.reasoner_protocol_failure
        self.audit.emit("session_end", result=result, messages=messages)
        return result
