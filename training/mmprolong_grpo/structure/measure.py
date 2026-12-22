"""One CPU pass over the frozen release, using only local tokenizer files and WebP headers."""

import argparse
import hashlib
import json
import math
import os
import struct
from collections import Counter
from pathlib import Path

SOURCE = Path("/media/data4/leizh/datasets/MMProLong")
MODEL = Path("/media/data5/leizh/models/Qwen3.5-9B")
REPO = Path(__file__).resolve().parents[3]
PROMPT = REPO / "agent/prompts/reasoner_v5c.txt"
SOURCE_SHA = "65774dad89a9ece419436019e650433ca6d036819b11583cf1c73b664f436dd6"


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dimensions(path):
    """Check RIFF bounds and dimensions, without loading or transcoding any pixels."""
    with path.open("rb") as f:
        h = f.read(32)
        size = os.fstat(f.fileno()).st_size
    if (
        len(h) < 30
        or h[:4] != b"RIFF"
        or h[8:12] != b"WEBP"
        or int.from_bytes(h[4:8], "little") + 8 != size
        or int.from_bytes(h[16:20], "little") + 20 > size
    ):
        raise ValueError("webp_header")
    if h[12:16] == b"VP8L" and h[20] == 47:
        n = int.from_bytes(h[21:25], "little")
        return (n & 16383) + 1, ((n >> 14) & 16383) + 1
    if h[12:16] == b"VP8X":
        return int.from_bytes(h[24:27], "little") + 1, int.from_bytes(
            h[27:30], "little"
        ) + 1
    if h[12:16] == b"VP8 " and h[23:26] == b"\x9d\x01\x2a":
        return tuple(i & 16383 for i in struct.unpack("<HH", h[26:30]))
    raise ValueError("webp_format")


def visual_tokens(w, h, *, thumbnail=True):
    if min(w, h) <= 0 or max(w, h) > 200 * min(w, h):
        raise ValueError("aspect_ratio")
    if thumbnail and max(w, h) > 1024:
        factor = 1024 / max(w, h)
        w, h = max(1, round(w * factor)), max(1, round(h * factor))
    x, y = max(1, round(w / 32)), max(1, round(h / 32))
    if x * y > 1024:
        scale = math.sqrt(1048576 / (w * h))
        x, y = math.floor(w * scale / 32), math.floor(h * scale / 32)
    elif x * y < 4:
        scale = math.sqrt(4096 / (w * h))
        x, y = math.ceil(w * scale / 32), math.ceil(h * scale / 32)
    return x * y


def measure(source, model, output):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    prompt = PROMPT.read_text()
    template = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True
    ).from_string((model / "chat_template.jinja").read_text())

    def length(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    # Cache only the constant prefix, split immediately after a special token.
    start, tail = template.render(
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": "MMQUESTION"},
        ],
        enable_thinking=False,
        add_generation_prompt=True,
    ).split("MMQUESTION")
    before, after = start.split("<|im_start|>user\n")
    prefix = length(before)
    if after:
        raise ValueError("unexpected template")
    output.mkdir(parents=True, exist_ok=False)
    stats = Counter()
    cache = {}
    data_hash = hashlib.sha256()
    with (
        (source / "annotations/all.jsonl").open("rb") as f,
        (output / "budget.jsonl").open("x") as budget,
        (output / "pages.jsonl").open("x") as log,
    ):
        for idx, line in enumerate(f):
            data_hash.update(line)
            r = json.loads(line)
            pages = sorted(
                r["evidence_pages"] if r["answerable"] else r["related_context_pages"]
            )
            text = (
                "<|im_start|>user\nQuestion: "
                + r["question"]
                + "".join(
                    f"page_index={p} full page image:<|vision_start|><|image_pad|><|vision_end|>"
                    for p in pages
                )
                + tail
            )
            base = prefix + length(text) - len(pages)
            raw = thumb = base
            error = None
            for p in pages:
                if type(p) != int or not 0 <= p < len(r["images"]):
                    error = "page_index"
                    break
                name = r["images"][p]
                if (
                    Path(name).is_absolute()
                    or ".." in Path(name).parts
                    or not name.startswith("images/")
                ):
                    raise ValueError("unsafe page path")
                if name not in cache:
                    try:
                        w, h = dimensions(source / name)
                        cache[name] = (
                            visual_tokens(w, h, thumbnail=False),
                            visual_tokens(w, h),
                            None,
                        )
                        info = {"width": w, "height": h}
                    except (ValueError, OSError) as e:
                        error = (
                            str(e) if isinstance(e, ValueError) else type(e).__name__
                        )
                        cache[name] = (0, 0, error)
                        info = {"error": error}
                    print(json.dumps(dict(path=name, **info)), file=log)
                a, b, issue = cache[name]
                raw += a
                thumb += b
                error = error or issue
            row = {
                "index": idx,
                "qid": r["id"],
                "answer_tokens": length(r["answer"]),
                "raw_tokens": raw if not error else None,
                "thumb_tokens": thumb if not error else None,
                "page_error": error,
            }
            print(json.dumps(row), file=budget)
            stats["rows"] += 1
            stats["issues"] += bool(error)
            stats["over_raw"] += raw > 8192 or len(pages) > 12
            stats["over_1024"] += thumb > 8192 or len(pages) > 12
            if (idx + 1) % 10000 == 0:
                print(idx + 1, len(cache), flush=True)
    if data_hash.hexdigest() != SOURCE_SHA:
        raise ValueError("release mismatch, quarantine measurements")
    meta = dict(
        stats,
        unique_pages=len(cache),
        dataset_sha=SOURCE_SHA,
        model=str(model),
        tokenizer_sha=file_sha(model / "tokenizer.json"),
        template_sha=file_sha(model / "chat_template.jinja"),
        prompt_sha=file_sha(PROMPT),
        code_sha=file_sha(Path(__file__)),
        budget_sha=file_sha(output / "budget.jsonl"),
        pages_sha=file_sha(output / "pages.jsonl"),
    )
    (output / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    measure(args.source, args.model, args.out)
