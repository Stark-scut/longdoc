"""Rejudge two cn5 E2E archives on the existing Reasoner and Agent cohorts."""

from collections import Counter
import re
from statistics import mean

import run_agent_baselines_v11 as local
from agent.logging import fingerprint, read, sha

v11 = local.v11
OUTPUT = v11.BENCH / "judge_v11_qwen35_9b_e2e_cn5"
SOURCES = {
    "oracle": v11.BENCH / "qwen35_gold_pages/merged.json",
    "full": v11.BENCH / "qwen35_a100_doc_prefix_mm4_rolling_seed0/merged.json",
    "reasoner_ids": v11.BENCH / v11.SOURCES["Base"] / "merged.json",
    "agent_ids": local.p0.BASELINE / "snapshot/inputs/cases.json",
}
FIELDS = ("doc_id", "question", "answer", "answer_format", "evidence_pages", "evidence_sources")


def parse_response(response):
    """Mirror upstream utils.parse_output(prefix='Answer:') without importing its GPU stack."""
    match = re.search(r"Answer:(.*)", response, flags=re.I | re.S)
    text = (match[1] if match else response).strip()
    return re.sub(r"^Answer:", "", text, flags=re.I).strip()


def indexed(source, field, count):
    rows = read(SOURCES[source])
    by_id = {r[field]: r for r in rows}
    if len(rows) != count or len(by_id) != count:
        raise ValueError(f"Expected {count} distinct questions in {SOURCES[source]}")
    return by_id


def prepare(args):
    gold = indexed("oracle", "benchmark_sample_index", 838)
    full = indexed("full", "_sample_index", 1082)
    reasoner = indexed("reasoner_ids", "benchmark_sample_index", 838)
    agent = indexed("agent_ids", "_sample_index", 859)
    answerable = {i for i, r in full.items() if r["answer_format"] != "None"}
    if (full.keys() != set(range(1082)) or answerable != agent.keys()
            or gold.keys() != reasoner.keys() or not gold.keys() <= answerable):
        raise ValueError("The E2E question indices do not match the frozen evaluation cohorts")
    templates = v11.prompts(v11.PROMPTS)
    cases, requests = [], {}
    for name, source, cohort in (("Oracle-cn5", gold, reasoner), ("E2E-cn5", full, agent)):
        print(f"{name} source={SOURCES['oracle' if source is gold else 'full']}")
        for idx, ref in sorted(cohort.items()):
            row = source[idx]
            if (any(row[k] != ref[k] or row[k] != agent[idx][k] for k in FIELDS)
                    or (source is gold and row["input_page_indices"] != ref["input_page_indices"])):
                raise ValueError(f"{name} #{idx}: question, reference or evidence mismatch")
            if row["status"] != "complete" or not 0 <= row["score"] <= 1:
                raise ValueError(f"{name} #{idx}: missing original score")
            # Both pred and extracted_res already passed through the old extractor.
            pred = parse_response(row["response"])
            if not pred:
                raise ValueError(f"{name} #{idx}: empty model response")
            route = "insufficient" if re.fullmatch(r"Not answerable\.?", pred, re.I) else "e2e"
            # Keep explicit refusals as text just like the upstream E2E evaluator.
            v11.append_prediction(cases, requests, row, name, idx, templates, args.model, pred, route)

    # The third view is a slice. Share the request IDs and verdicts with the 859-row run.
    matched = [dict(c, run="E2E-cn5-matched838") for c in cases
               if c["run"] == "E2E-cn5" and c["id"] in gold]
    cases.extend(matched)
    for name, expected in (("Oracle-cn5", 54.359), ("E2E-cn5", 50.713), ("E2E-cn5-matched838", 50.581)):
        group = [c for c in cases if c["run"] == name]
        acc = 100 * mean(c["old_score"] for c in group)
        if round(acc, 3) != expected:
            raise ValueError(f"{name}: unexpected original ACC {acc}")
        print(f"{name}  n={len(group)}  original ACC={acc:.3f}%")
    plan = dict(mode="cn5_e2e", model=args.model, base_url=args.base_url,
                generation=v11.GENERATION, prompt_sha256=sha(v11.PROMPTS),
                sources={k: str(p.relative_to(v11.ROOT)) for k, p in SOURCES.items()},
                source_sha256={k: sha(p) for k, p in SOURCES.items()},
                prediction="parse_output(response, prefix='Answer:')",
                source_rows=len(gold) + len(agent), rows=len(cases),
                routes=dict(Counter(c["route"] for c in cases)),
                unique_requests=len(requests), request_set_hash=fingerprint(sorted(requests)))
    return plan, cases, requests


def run(args):
    local.run_local(args, OUTPUT, *prepare(args), title=(
        "cn5 E2E 档案复评 · MMLongBench-Doc v1.1\n\n"
        "Oracle 仅输入标注页，E2E 输入原文档。复用抽取前的 response。"
        "第三行是第二行与 Oracle 共有的 838 题，复用同一判分，逐题表按 run 区分。"
        "旧分来自 cn5 档案，飞书手录的 0、2 号实验另存。"))


if __name__ == "__main__":
    local.launch(__doc__, OUTPUT, run, port=28787)
