"""Page search, image-only reads, explicit stores and memory-based reasoning."""
from collections import Counter
import json
import time
from .client import Failure
from .documents import tokens
from .reasoner import ReasonerProtocolFailure, reason
from .retrieval import rank_pages

INITIAL_SEARCH_SOURCE = "controller_initial_search"
REASONER_ARGUMENTS = {"scope": "all"}

def locator_actions(config, evidence, round_number):
    """Restrict the last decisions only. None leaves the normal protocol in force."""
    if not (config.get("reserve_store_round") or config.get("late_store_round")):
        return None
    if round_number == config["max_rounds"] - 2 and not evidence.read_pages:
        return ("read_page",)
    if round_number == config["max_rounds"] - 1:
        if evidence.pages:
            return ("store", "call_reasoner")
        return ("store",) if evidence.read_pages else ()
    return None

def schemas(max_pages):
    def function(name, description, properties, required):
        return {"type": "function", "function": {"name": name, "description": description,
                "parameters": {"type": "object", "properties": properties, "required": required,
                               "additionalProperties": False}}}
    pages = {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 1}
    return [
        function("search", "Search this document; return ranked 0-based page indices and short OCR snippets.",
                 {"query": {"type": "string"}, "top_k": {"type": "integer", "minimum": 1}}, ["query"]),
        function("read_page", "Read whole page images with page indices only. No OCR text, titles or crops are returned.",
                 {"pages": {**pages, "maxItems": max_pages}}, ["pages"]),
        function("store", "Add relevant, successfully read pages to evidence memory. "
                 "Pages accumulate across calls; duplicates are ignored. Stored pages cannot be removed or replaced.",
                 {"pages": pages}, ["pages"]),
        function("call_reasoner",
                 "Reason over ALL pages in evidence memory, with their full images, OCR and crops. "
                 'Call store first. Pass {"scope":"all"}. Calling Reasoner does not change memory.',
                 {"scope": {"type": "string", "enum": [REASONER_ARGUMENTS["scope"]]}}, ["scope"]),
    ]

class Tools:
    def __init__(self, question, evidence, client, audit, config):
        self.question, self.evidence, self.client, self.audit, self.config = question, evidence, client, audit, config
        self.last_reason = None
        self.reasoner_protocol_failure = None
        self.count = 0
        self.counts = Counter()
        self.candidate_ranks = {}

    def unread_candidates(self, limit=5):
        # Compare ranks within searches, never raw scores across different queries.
        ranked = sorted((rank, source, page) for page, (rank, source) in self.candidate_ranks.items()
                        if page not in self.evidence.read_pages)
        return [{"page": page, "source": source, "rank": rank} for rank, source, page in ranked[:limit]]

    def initial_search(self):
        args = {"query": self.question, "top_k": min(10, len(self.evidence.document.pages))}
        call = {"function": {"name": "search", "arguments": json.dumps(args, ensure_ascii=False)}}
        return self.execute(call, controller_initial=True)

    def execute(self, call, *, observed_read_pages=None, controller_initial=False, allowed=None):
        started = time.monotonic() if controller_initial else None
        self.count += 1
        name = call["function"]["name"]
        self.counts[name] += 1
        try:
            if allowed is not None and name not in allowed:
                raise Failure("round_restriction", "Allowed tools this round: " + ", ".join(allowed), True)
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
            except (ValueError, TypeError) as exc:
                raise Failure("invalid_arguments", "Tool arguments must be JSON", True) from exc
            if not isinstance(args, dict):
                raise Failure("invalid_arguments", "Tool arguments must be an object", True)
            parts = []
            if name == "search":
                if set(args) - {"query", "top_k"} or not isinstance(args.get("query"), str) or not args["query"].strip():
                    raise Failure("invalid_arguments", "search requires a nonempty query", True)
                top = args.get("top_k", min(5, len(self.evidence.document.pages)))
                if type(top) is not int or not 1 <= top <= len(self.evidence.document.pages):
                    raise Failure("invalid_arguments", "top_k must be within the document page count", True)
                document = self.evidence.document
                query = args["query"]
                retrieval = self.config.get("colembed")
                if retrieval:
                    ranking = rank_pages(retrieval, document.doc_id, query, top, document.pages)
                    result = document.search_hits(set(tokens(query)), ranking)
                else:
                    result = document.search(query, top)
                if self.config.get("show_unread_candidates"):
                    source = "initial" if controller_initial else "supplementary"
                    for rank, hit in enumerate(result, 1):
                        page = hit["page"]
                        candidate = (rank, source)
                        if page not in self.candidate_ranks or candidate < self.candidate_ranks[page]:
                            self.candidate_ranks[page] = candidate
            elif name == "read_page":
                pages = args.get("pages")
                if (set(args) != {"pages"} or not isinstance(pages, list) or
                    not 1 <= len(pages) <= self.config["read_page_max"] or
                    any(type(p) is not int or p not in self.evidence.document.pages for p in pages)):
                    raise Failure("invalid_arguments", "Invalid pages: use 0-based indices within read_page_max", True)
                pages = list(dict.fromkeys(pages))
                parts = self.evidence.document.render_locator(pages)
                self.evidence.read_pages.update(pages)
                result = {"pages": pages}
            elif name == "store":
                if set(args) != {"pages"}:
                    raise Failure("invalid_arguments", "store requires exactly pages; memory is append-only", True)
                pages = args["pages"]
                if (observed_read_pages is not None and isinstance(pages, list) and
                    any(type(p) is int and p not in observed_read_pages for p in pages)):
                    raise Failure("invalid_evidence_pages",
                                  "Locator must receive read_page observations before storing those pages; "
                                  "store them on the next turn", True)
                result = self.evidence.store(pages)
            elif name == "call_reasoner":
                if args != REASONER_ARGUMENTS:
                    raise Failure("invalid_arguments", 'call_reasoner requires exactly {"scope":"all"}', True)
                result = reason(self.question, self.evidence, self.client,
                                v2=self.config.get("reasoner_v2", False) or self.config.get("reasoner_v5c", False))
                self.last_reason = result
            else:
                raise Failure("unknown_tool", name, True)
            outcome = {"ok": True, "tool": name, "result": result,
                       "evidence_pages": sorted(self.evidence.pages), "evidence_version": self.evidence.version}
        except Failure as exc:
            if isinstance(exc, ReasonerProtocolFailure):
                self.reasoner_protocol_failure = {"raw_generation": exc.raw, "route": exc.route}
            outcome = {"ok": False, "tool": name, "error": exc.as_dict(),
                       "evidence_pages": sorted(self.evidence.pages), "evidence_version": self.evidence.version}
            parts = []
        # Do not serialize the internal page record/outcome into successful read_page observations.
        content = parts if name == "read_page" and outcome["ok"] else [
            {"type": "text", "text": json.dumps(outcome, ensure_ascii=False)}]
        if controller_initial:
            observation = {"type": "text", "text": "<initial_search_result>\n" +
                           content[0]["text"] + "\n</initial_search_result>"}
            self.audit.emit("tool_result", name=name, source=INITIAL_SEARCH_SOURCE, arguments=args,
                            outcome=outcome, observation=observation, seconds=time.monotonic() - started)
            return observation, outcome
        message = {"role": "tool", "tool_call_id": call["id"], "content": content}
        self.audit.emit("tool_result", name=name, tool_call_id=call["id"], outcome=outcome, message=message)
        return message, outcome
