"""Run the Agent Reasoner and scorer on already selected evidence parts."""

from pathlib import Path
from uuid import uuid4

from agent import client as agent_client, reasoner, reasoner_json_recovery, scoring
from agent.client import Client, Failure
from agent.scoring import score_candidate
from agent.config import defaults
from agent.logging import Audit, sha


def protocol(prompt_path=None, candidate_prompt=None):
    if prompt_path is not None and not prompt_path.read_text(encoding="utf-8").strip():
        raise ValueError(f"Empty Reasoner prompt: {prompt_path}")
    files = {Path(path).name: sha(path) for path in (
        Path(scoring.__file__).parent / "prompts/extract.txt",
        agent_client.__file__, reasoner.__file__, reasoner_json_recovery.__file__, scoring.__file__)}
    if prompt_path is None:
        files[reasoner.V2_PROMPT.name] = sha(reasoner.V2_PROMPT)
    else:
        files["reasoner_prompt"] = {"path": str(prompt_path), "sha256": sha(prompt_path)}
    if candidate_prompt is not None:
        if not candidate_prompt.read_text(encoding="utf-8").strip():
            raise ValueError(f"Empty extraction prompt: {candidate_prompt}")
        files.pop("extract.txt")
        files["candidate_first"] = sha(candidate_prompt)
    return files


def configuration(args):
    config = defaults()
    config.update(reasoner_v2=True, seed=args.seed, min_pixels=1024, max_pixels=args.max_pixels)
    config["roles"]["reasoner"].update(url=args.base_url, model=args.model,
                                      max_tokens=args.max_tokens, timeout=args.timeout)
    config["roles"]["extractor"].update(url=args.extractor_base_url, model=args.extractor_model,
                                        max_tokens=args.extract_max_tokens, timeout=args.timeout)
    return config


class QuestionAudit(Audit):
    def __init__(self, path, assets, sample):
        super().__init__(path, assets, asset_mode="reference")
        self.sample = sample

    def emit(self, event, **fields):
        value = super().emit(event, **fields)
        if event == "llm_response" and fields["role"] in {"reasoner", "extractor"}:
            role, response = fields["role"], fields["response"]
            choices = response.get("choices") or []
            choice = choices[0] if choices else {}
            self.sample["generation" if role == "reasoner" else "extraction"] = {
                "finish_reason": choice.get("finish_reason"),
                "usage": response.get("usage"), "elapsed_seconds": fields["seconds"],
            }
            if role == "reasoner":
                self.sample["response"] = (choice.get("message") or {}).get("content")
        if event == "reasoner_recovery":
            self.sample["reasoner_parse_route"] = fields["route"]
        return value


def evaluate(sample, args, config, evidence, paths, commit, *, extract, prompt=None, candidate_prompt=None):
    trace_dir = args.output.parent / "reasoner_traces"
    trace = trace_dir / f"sample_{sample['_sample_index']:04d}" / (uuid4().hex + ".jsonl")
    audit = QuestionAudit(trace, trace_dir / "assets", sample)
    client = Client(config, audit)
    try:
        if sample.get("reasoner_outcome") not in {"answerable", "protocol_fallback", "insufficient"}:
            sample.update(generation_input=evidence.describe(paths), reasoner_trace=str(trace))
            sample.pop("reasoner_parse_route", None)
            sample.pop("reasoner_failure_code", None)
            try:
                parts = evidence.content(paths)
                if prompt is None:
                    parsed = reasoner.reason_from_parts(sample["question"], parts, client, v2=True)
                else:
                    parsed = reasoner.reason_v2(client, [
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": [{"type": "text", "text": "Question: " + sample["question"]},
                                                     *parts]},
                    ])
                    reasoner.validate_result(parsed)
                sample.update(last_reasoner_result=parsed, reasoner_outcome=parsed["status"])
                if parsed["status"] == "answerable":
                    sample.update(execution_status="completed", stop_reason="reasoner_answerable",
                                  raw_answer=parsed["answer"])
            except reasoner.ReasonerProtocolFailure as exc:
                sample.update(execution_status="error", stop_reason=exc.code, reasoner_outcome="protocol_fallback",
                              reasoner_protocol_failure={"raw_generation": exc.raw, "route": exc.route})
            except Failure as exc:
                sample.update(reasoner_outcome="error", reasoner_failure_code=exc.code)
                sample["reasoner_failed_response"] = sample.pop("response", None)
                raise
            sample["status"] = "predicted"
            commit()
        if sample["reasoner_outcome"] == "insufficient":
            sample.update(status="not_answered", scoring_status="not_answered")
        elif extract:
            sample["scoring_trace"] = str(trace)
            try:
                if candidate_prompt is None:
                    scoring.score(sample, sample, client)
                else:
                    score_candidate(sample, client, candidate_prompt)
            except Exception:
                sample["scoring_status"] = "error"
                raise
            sample["status"] = "complete"
    finally:
        client.close()
