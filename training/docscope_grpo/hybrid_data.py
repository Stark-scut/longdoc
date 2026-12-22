"""Freeze the Dev-only, paired T1 curriculum from the original eight-sample run."""

import json
import random
from collections import Counter
from pathlib import Path

from agent.logging import atomic, read, sha
from agent.reasoner import V5C_PROMPT
from training.reasoner_rl.docscope import DATA, SEED, D, jsonl, lines

from .dev_infer import DEFAULT_OUT, IMAGE
from .dev_judge import PROMPT
from .prepare import BASE, MAX_IMAGES, PROMPT_LIMIT

JUDGE = DEFAULT_OUT / "judge_qwen35_9b_docscope"
DIFFICULTY = JUDGE / "analysis_978/answerable_structured_difficulty.jsonl"


def schedule(pool):
    """One pass plus one replay of every mixed question, distributed over 4-prompt batches."""
    rng = random.Random(SEED)
    replay = [(row, dict(meta, replay=True)) for row, meta in pool if 0 < meta["hits"] < 8]
    rng.shuffle(replay)
    rng.shuffle(pool)
    count = len(pool) + len(replay)
    if count % 4 or len(replay) < count // 4:
        raise ValueError("Recheck frozen split and four-question batch plan")
    batches = [[replay[i]] for i in range(count // 4)]
    for i, pair in enumerate(replay[len(batches) :]):
        batches[i].append(pair)
    # Keep the same prompt out of a single rollout batch (also works at batch 8).
    for batch in batches:
        while len(batch) < 4:
            taken = {m["qid"] for _, m in batch}
            choices = [i for i, (_, m) in enumerate(pool) if m["qid"] not in taken]
            if not choices:
                raise ValueError("Cannot form distinct prompt groups")
            batch.append(pool.pop(choices[-1]))
        rng.shuffle(batch)
    rng.shuffle(batches)
    return [pair for batch in batches for pair in batch]


def prepare(root):
    frozen = read(DEFAULT_OUT / "manifest.json")
    inputs = DEFAULT_OUT / "inputs.jsonl"
    benchmark = D / "benchmark.json"
    split_file = DATA / "split.jsonl"
    source = frozen["source"]
    if (
        sha(inputs) != frozen["inputs_sha"]
        or sha(benchmark) != source["benchmark"]
        or sha(V5C_PROMPT) != source["prompt"]
        or source["sampling"]["n"] != 8
        or sha(PROMPT) != read(JUDGE / "manifest.json")["prompt_sha"]
    ):
        raise ValueError("Changed Dev input, reference or prompt")
    cases = {q["id"]: q for q in read(benchmark)}
    split = {s["id"]: s for s in lines(split_file)}
    held_out = {
        q["pdf"]["doc_id_str"]
        for q in cases.values()
        if q["split"] == "test" or split[q["id"]]["split"] == "validation"
    }
    difficulty = {r["qid"]: r for r in lines(DIFFICULTY)}
    if len(difficulty) != 367:
        raise ValueError("Incomplete answerable difficulty records")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    system = V5C_PROMPT.read_text()
    pool, rejected, seen = [], [], set()
    for r in lines(inputs):
        qid, doc = r["qid"], r["doc_id"]
        q, s = cases[qid], split[qid]
        if (
            qid in seen
            or q["split"] != "dev"
            or doc != q["pdf"]["doc_id_str"]
            or doc != s["doc_id"]
            or r["question"] != q["question"]
            or r["evidence_pages_1based"] != sorted({e["page"] for e in q["evidences"]})
            or r["gold_answer"] != q["answer"]["answer_text"]
            or r["is_answerable"] != q["answer"]["is_answerable"]
        ):
            raise ValueError(f"Invalid Dev record {qid}")
        seen.add(qid)
        reason = None
        if s["split"] != "train":
            reason = s["reason"] or s["split"]
        elif doc in held_out:
            raise ValueError(f"Held-out document in train: {doc}")
        elif len(r["images"]) > MAX_IMAGES or r["est_tokens"] > PROMPT_LIMIT:
            reason = "budget"
        if reason:
            rejected.append({"qid": qid, "reason": reason})
            continue
        hits = -1
        if r["is_answerable"]:
            h = difficulty[qid]
            hits = h["structured_answer_correct"]
            if (
                h["total"] != 8
                or not 0 <= hits <= 8
                or h["question"] != r["question"]
                or h["gold_answer"] != r["gold_answer"]
                or h["doc_id"] != doc
            ):
                raise ValueError(f"Difficulty mismatch {qid}")
        # Recover the user turn without passing the assistant template or reference to the model.
        user = r["prompt"].split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        rendered = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        content = user.replace(IMAGE, "<image>")
        if (
            rendered != r["prompt"]
            or not user.startswith("Question: " + r["question"])
            or content.count("<image>") != len(r["images"])
            or "<|" in content
            or not all(Path(f).is_file() for f in r["images"])
        ):
            raise ValueError(f"Invalid prompt or image inventory {qid}")
        messages[1]["content"] = content
        ref = {k: r[k] for k in ("qid", "question", "gold_answer", "is_answerable")}
        row = {"messages": messages, "images": r["images"], "solution": json.dumps(ref, ensure_ascii=False)}
        meta = {
            "qid": qid,
            "doc": doc,
            "hits": hits,
            "replay": False,
            "answerable": r["is_answerable"],
            "tokens": r["est_tokens"],
            "images": len(r["images"]),
            "pages": r["evidence_pages_1based"],
        }
        pool.append((row, meta))
    if seen != {i for i, q in cases.items() if q["split"] == "dev"}:
        raise ValueError("Missing Dev inputs")
    counts = Counter(m["hits"] for _, m in pool)
    pairs = schedule(pool)
    if (len(pairs), len({m["qid"] for _, m in pairs}), counts[-1]) != (376, 264, 15):
        raise ValueError(f"Unexpected Dev schedule {counts}")
    data = root / "fixed.jsonl"
    jsonl(data, (row for row, _ in pairs))
    jsonl(root / "fixed.audit.jsonl", (m for _, m in pairs))
    jsonl(root / "excluded.jsonl", rejected)
    report = {
        "seed": SEED,
        "unique": sum(counts.values()),
        "answerable": sum(counts.values()) - counts[-1],
        "unanswerable": counts[-1],
        "hits": counts,
        "replay": sum(m["replay"] for _, m in pairs),
        "rows": len(pairs),
        "max_tokens": max(m["tokens"] for _, m in pairs),
        "max_images": max(m["images"] for _, m in pairs),
        "docs": len({m["doc"] for _, m in pairs}),
        "excluded": Counter(r["reason"] for r in rejected),
        "sha256": sha(data),
        "hashes": {str(p): sha(p) for p in (inputs, benchmark, split_file, DIFFICULTY, V5C_PROMPT, PROMPT)},
    }
    atomic(root / "data.json", report)
    print("Frozen Dev inputs:", {k: v for k, v in report.items() if k != "hashes"}, flush=True)
    return report
