"""Freeze answerable T1 pilot and independent, matched image-only throughput shards."""

import base64
import hashlib
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from ..structure.measure import (
    MODEL,
    PROMPT,
    REPO,
    SOURCE,
    SOURCE_SHA,
    file_sha,
    visual_tokens,
)

RELEASE = REPO / "output/mmprolong_grpo/rule_v3_20261221/release"
N = 8
# kind, pages, page hint, pilot quota, weight per 48 benchmark prompts.
# Give the four-page tail one slot per GPU even for a small benchmark.
_STRATA = (
    ("multi_distributed", 3, False, 10, 1),
    ("multi_distributed", 2, False, 90, 4),
    ("multi_local", 4, True, 10, 1),
    ("multi_local", 3, True, 30, 1),
    ("multi_local", 2, False, 110, 5),
    ("multi_local", 2, True, 100, 5),
    ("reasoning", 2, False, 200, 9),
    ("reasoning", 1, False, 150, 7),
    ("reasoning", 1, True, 50, 3),
    ("single", 1, False, 180, 9),
    ("single", 1, True, 70, 3),
)


@lru_cache(maxsize=1)
def image_prompt():
    text = PROMPT.read_text()
    text = text.replace(
        "(full-page images, OCR text, and available crops)", "(full-page images only)"
    )
    text = text.replace(
        "Combine full-page images (layout, reading order, visual elements), OCR text, and crops (fine visual details) carefully.",
        "Inspect the full-page images carefully, including layout, reading order, text, and fine visual details.",
    )
    if "OCR" in text or "crop" in text.lower():
        raise ValueError("unexpected reference prompt")
    return text


def _hash(seed, key):
    return hashlib.sha256(f"{seed}|{key}".encode()).digest()


def _weights(n):
    if type(n) is not int or n < 1:
        raise ValueError("per_gpu must be positive")
    scaled = [s[4] * n for s in _STRATA]
    counts = [v // 48 for v in scaled]
    for idx in sorted(range(len(counts)), key=lambda i: scaled[i] % 48, reverse=True)[
        : n - sum(counts)
    ]:
        counts[idx] += 1
    return counts


def _sample(rows, n, seed):
    pools = defaultdict(list)
    for r in rows:
        if (
            r["status"] == "candidate"
            and r["split"] == "train"
            and r["variant"] == "T1"
            and r["answerable"] is True
            and not r["known_example"]
        ):
            item = {
                k: r[k]
                for k in (
                    "qid",
                    "question",
                    "document_id",
                    "group_id",
                    "kind",
                    "pages",
                    "raw_tokens",
                    "page_hint",
                    "ref_sha",
                )
            }
            item["seed"] = (
                int.from_bytes(_hash(seed, "draw|" + item["qid"])[:7], "big") * N
            )
            pools[r["kind"], len(r["pages"]), r["page_hint"]].append(item)
    for pool in pools.values():
        pool.sort(key=lambda r: _hash(seed, r["qid"]), reverse=True)
    seen = set()

    def take(key):
        while pools[key]:
            r = pools[key].pop()
            if r["group_id"] not in seen:
                seen.add(r["group_id"])
                return r
        raise ValueError(f"insufficient distinct documents in {key}, reduce per_gpu")

    # Pilot remains fixed when the number of timing samples changes.
    pilot = [take(s[:3]) for s in _STRATA for _ in range(s[3])]
    pilot.sort(key=lambda r: _hash(seed, "pilot|" + r["qid"]))
    shards = [
        {
            "warmup": [take(("single", 1, False)), take(("multi_local", 4, True))],
            "bench": [],
        }
        for _ in range(2)
    ]
    keys = [
        s[:3] for s, num in zip(_STRATA, _weights(n), strict=True) for _ in range(num)
    ]
    order = sorted(range(n), key=lambda i: _hash(seed, f"order|{i}"))
    for i in order:
        for shard in shards:
            shard["bench"].append(take(keys[i]))
    return pilot, shards


def _images(row):
    doc = row["document_id"]
    if not doc or doc in (".", "..") or "/" in doc or "\\" in doc:
        raise ValueError("invalid document identifier")
    pages = row["pages"]
    if (
        not 1 <= len(pages) <= 4
        or any(type(p) is not int or p < 0 for p in pages)
        or sorted(set(pages)) != pages
    ):
        raise ValueError("invalid evidence pages")
    return [f"images/{doc}/page{p:03d}.webp" for p in pages]


def _messages(row, urls):
    content = [{"type": "text", "text": "Question: " + row["question"]}]
    for p, url in zip(row["pages"], urls, strict=True):
        content.append({"type": "text", "text": f"\npage_index={p} full page image:"})
        content.append({"type": "image_url", "image_url": {"url": url}})
    return [
        {"role": "system", "content": image_prompt()},
        {"role": "user", "content": content},
    ]


def request(row: dict, model: str) -> dict:
    """Build one OpenAI request from the original bytes. No reference enters the payload."""
    urls = []
    for name, sha in zip(_images(row), row["image_sha256"], strict=True):
        data = (SOURCE / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"page changed: {name}")
        urls.append("data:image/webp;base64," + base64.b64encode(data).decode("ascii"))
    return {
        "model": model,
        "messages": _messages(row, urls),
        "temperature": 0.8,
        "top_p": 1.0,
        "top_k": 0,
        "n": N,
        "max_tokens": 1024,
        "stream": False,
        "seed": row["seed"],
        "chat_template_kwargs": {"enable_thinking": False},
    }


def _stats(rows):
    counts = sorted(r["prompt_tokens"] for r in rows)
    return {
        "questions": len(rows),
        "images": sum(len(r["pages"]) for r in rows),
        "kinds": dict(Counter(r["kind"] for r in rows)),
        "page_counts": dict(Counter(str(len(r["pages"])) for r in rows)),
        "page_hints": sum(r["page_hint"] for r in rows),
        "input_bytes": sum(r["input_bytes"] for r in rows),
        "tokens_mean": round(sum(counts) / len(rows), 2),
        "tokens_p95": counts[math.ceil(0.95 * len(counts)) - 1],
        "tokens_max": counts[-1],
    }


def prepare(out: Path, *, per_gpu: int = 48, seed: int = 20261221) -> dict:
    """Use only local CPU files. Freeze inputs and preflight without contacting a server."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from PIL import Image
    from tokenizers import Tokenizer

    info = json.loads((RELEASE / "summary.json").read_text())
    if (
        info["dataset_sha"] != SOURCE_SHA
        or info["measure"]["prompt_sha"] != file_sha(PROMPT)
        or info["measure"]["tokenizer_sha"] != file_sha(MODEL / "tokenizer.json")
        or info["measure"]["template_sha"] != file_sha(MODEL / "chat_template.jinja")
    ):
        raise ValueError("dataset or tokenizer/template drift")
    hashes = {
        k: file_sha(RELEASE / k)
        for k in ("train_candidates.jsonl", "train_pages.jsonl")
    }
    if any(info["files"][k] != v for k, v in hashes.items()):
        raise ValueError("training files changed")
    with (RELEASE / "train_candidates.jsonl").open() as f:
        pilot, shards = _sample(map(json.loads, f), per_gpu, seed)
    with (RELEASE / "train_pages.jsonl").open() as f:
        lookup = {
            (r["document_id"], r["page_index"]): r["image"] for r in map(json.loads, f)
        }
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    template = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True
    ).from_string((MODEL / "chat_template.jinja").read_text())
    fixture = [r for s in shards for r in s["warmup"] + s["bench"]]
    selected = fixture + pilot
    for key in ("qid", "seed", "group_id", "document_id"):
        if len({r[key] for r in selected}) != len(selected):
            raise ValueError(f"shared {key} across pilot, warmup or benchmark")
    for number, r in enumerate(selected):
        names = _images(r)
        if names != [lookup[(r["document_id"], p)] for p in r["pages"]]:
            raise ValueError("page mapping mismatch")
        # Template consumes image blocks by type. No base64 is needed to count placeholders.
        text = template.render(
            messages=_messages(r, [""] * len(names)),
            enable_thinking=False,
            add_generation_prompt=True,
        )
        if text.count("<|image_pad|>") != len(names):
            raise ValueError("template image count mismatch")
        total = len(tokenizer.encode(text, add_special_tokens=False).ids)
        r["image_sha256"] = []
        r["input_bytes"] = 0
        for name in names:
            data = (SOURCE / name).read_bytes()
            r["image_sha256"].append(hashlib.sha256(data).hexdigest())
            r["input_bytes"] += len(data)
            with Image.open(BytesIO(data), formats=["WEBP"]) as im:
                if getattr(im, "is_animated", False):
                    raise ValueError("expected static WebP")
                if number < len(fixture):
                    im.load()
                total += visual_tokens(*im.size, thumbnail=False) - 1
        if total + 1024 > 8192:
            raise ValueError(f"prompt too long: {r['qid']}")
        r["prompt_tokens"] = total
    with (out / "pilot1000.jsonl").open("x") as f:
        for r in pilot:
            print(json.dumps(r, ensure_ascii=False, separators=(",", ":")), file=f)
    workload = {
        "seed": seed,
        "per_gpu": per_gpu,
        "n": N,
        "shards": shards,
        "pilot": _stats(pilot),
        "bench": [_stats(s["bench"]) for s in shards],
        "system_prompt": image_prompt(),
        "files": hashes,
        "dataset_sha": SOURCE_SHA,
        "prompt_sha": hashlib.sha256(image_prompt().encode()).hexdigest(),
        "template_sha": info["measure"]["template_sha"],
        "tokenizer_sha": info["measure"]["tokenizer_sha"],
        "pilot_sha": file_sha(out / "pilot1000.jsonl"),
    }
    with (out / "workloads.json").open("x") as f:
        print(json.dumps(workload, ensure_ascii=False, indent=2), file=f)
    return workload
