"""Build a fixed T1/T2 pilot. Keep audit labels out of the policy input."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import random
import re

from PIL import Image

from agent.documents import Documents
from agent.logging import atomic, read, sha
from agent.reasoner import V5C_PROMPT
from training.reasoner_rl.docscope import DATA, D, R, SEED, jsonl, lines
from training.reasoner_rl.doc_inputs import LIVE, live_config
from .reward import number

BASE = R.parent.parent / "models/Qwen3.5-9B"
OUT = R / "output/docscope_grpo_pilot"
PROMPT_LIMIT = 6144
MAX_IMAGES = 12


@lru_cache(maxsize=1024)
def image_tokens(path):
    from qwen_vl_utils.vision_process import smart_resize
    with Image.open(path) as im:
        h, w = smart_resize(im.height, im.width, factor=32, min_pixels=4096, max_pixels=1048576)
    return h * w // 1024


def encode(doc, pages, question, tokenizer, *, prompt_limit=None):
    content = ["Question: " + question]
    images = []
    for part in doc.render(sorted(pages)):
        if part["type"] == "text":
            content.append(part["text"])
        else:
            images.append(part["image_url"]["url"].source["path"])
            content.append("<image>")
    user = "".join(content)
    if user.count("<image>") != len(images) or re.search(r"<\|[^>]*\|>|<video>|<audio>", user):
        return None, "special_token"
    if len(images) > MAX_IMAGES:
        return None, "images"
    messages = [{"role": "system", "content": V5C_PROMPT.read_text()}, {"role": "user", "content": user}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    text = text.replace("<image>", "<|vision_start|><|image_pad|><|vision_end|>")
    n = len(tokenizer.encode(text, add_special_tokens=False)) + sum(image_tokens(p) - 1 for p in images)
    if n > (PROMPT_LIMIT if prompt_limit is None else prompt_limit):
        return None, "tokens"
    return dict(messages=messages, images=images), n


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    build = read(LIVE / "build.json")
    for name, digest in build["hashes"].items():
        if sha(LIVE / name) != digest:
            raise ValueError("Different source data: " + name)
    splits = {x["id"]: x for x in lines(DATA / "split.jsonl")
              if x["split"] in ("train", "validation") and x["is_answerable"]}
    train = {s["doc_id"] for s in splits.values() if s["split"] == "train"}
    val = {s["doc_id"] for s in splits.values() if s["split"] == "validation"}
    assert train.isdisjoint(val)
    docs = Documents(live_config(), train | val, max_cached=4)
    samples = {"train": [], "validation": []}
    counts = Counter()
    for q in read(D / "benchmark_ocr_aligned.json"):
        info = splits.get(q["id"])
        if not info:
            continue
        split = info["split"]
        assert q["split"] == "dev" and q["pdf"]["doc_id_str"] == info["doc_id"] and q["answer"]["is_answerable"]
        ref = q["answer"]["answer_text"].strip()
        if number(ref) is None:
            counts[split + "_non_numeric"] += 1
            continue
        if any(not s.get("semantic_sufficient") or not s.get("type_compatible")
               for e in q["evidences"] for s in e["source_evidences"]):
            counts[split + "_alignment_review"] += 1
            continue
        gold = {e["page"] - 1 for e in q["evidences"]}
        doc = docs[info["doc_id"]]
        assert gold and len(gold) == info["gold_count"] and gold <= doc.pages.keys()
        for e in q["evidences"]:
            assert any(b["block_id"] == e["ocr_block_id"] and b["bbox"] == e["bbox"]
                       for b in doc.pages[e["page"]-1].blocks)
        first, size = encode(doc, gold, q["question"], tok)
        if first is None:
            counts[split + "_over_" + str(size)] += 1
            continue
        pairs = [("T1", first, size, gold)]
        # A page with lexical overlap is a candidate distractor, not a verified negative.
        for hit in doc.search(q["question"], len(doc.pages)):
            page = hit["page"]
            if page in gold or hit["score"] <= 0 or not doc.texts[page].strip():
                continue
            pages = gold | {page}
            second, n = encode(doc, pages, q["question"], tok)
            if second:
                pairs.append(("T2", second, n, pages))
                break
        for state, row, length, pages in pairs:
            meta = dict(qid=q["id"], doc_id=info["doc_id"], state=state, gold=sorted(gold),
                        pages=sorted(pages), est_tokens=length, n_images=len(row["images"]),
                        old_sft_doc=info["old_sft_doc"])
            samples[split].append((dict(**row, solution=ref), meta))
            counts[split + "_" + state] += 1
    report = dict(counts=dict(counts), seed=SEED, split_sha=sha(DATA/'split.jsonl'), prompt_sha=sha(V5C_PROMPT))
    for split, data in samples.items():
        if not data:
            raise ValueError("No data in " + split)
        random.Random(SEED).shuffle(data)
        jsonl(OUT / f"{split}.jsonl", (row for row, meta in data))
        jsonl(OUT / f"{split}.audit.jsonl", (meta for row, meta in data))
        report[split] = dict(questions=len({m['qid'] for _,m in data}), docs=len({m['doc_id'] for _,m in data}),
                             rows=len(data), max_est_tokens=max(m['est_tokens'] for _,m in data),
                             max_images=max(m['n_images'] for _,m in data), sha=sha(OUT/f"{split}.jsonl"))
    atomic(OUT / "manifest.json", report)
    print(report)


if __name__ == "__main__":
    main()
