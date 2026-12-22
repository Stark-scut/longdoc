"""Freeze original WebP bytes and prompt lengths for a new image-only batch."""

import hashlib
import json
from io import BytesIO

from .structure.measure import MODEL, SOURCE, visual_tokens
from .throughput import inputs


def enrich(rows: list[dict], *, decode=True, progress=None) -> None:
    """Populate each row in place using the pilot template and visual token budget."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from PIL import Image
    from tokenizers import Tokenizer

    lookup = {}
    with (inputs.RELEASE / "train_pages.jsonl").open() as f:
        for page in map(json.loads, f):
            key = (page["document_id"], page["page_index"])
            if key in lookup:
                raise ValueError(f"duplicate release page: {key}")
            lookup[key] = page["image"]

    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    template = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True
    ).from_string((MODEL / "chat_template.jinja").read_text())
    for number, row in enumerate(rows, 1):
        names = inputs._images(row)
        if names != [lookup.get((row["document_id"], p)) for p in row["pages"]]:
            raise ValueError(f"page mapping mismatch: {row['qid']}")
        text = template.render(
            messages=inputs._messages(row, [""] * len(names)),
            enable_thinking=False,
            add_generation_prompt=True,
        )
        if text.count("<|image_pad|>") != len(names):
            raise ValueError(f"template image count mismatch: {row['qid']}")
        total = len(tokenizer.encode(text, add_special_tokens=False).ids)
        hashes = []
        size = 0
        for name in names:
            data = (SOURCE / name).read_bytes()
            hashes.append(hashlib.sha256(data).hexdigest())
            size += len(data)
            with Image.open(BytesIO(data), formats=["WEBP"]) as im:
                if getattr(im, "is_animated", False):
                    raise ValueError(f"expected static WebP: {name}")
                if decode:
                    im.load()
                total += visual_tokens(*im.size, thumbnail=False) - 1
        if not 0 < total <= 8192 - 1024:
            raise ValueError(f"invalid prompt length {total}: {row['qid']}")
        row.update(image_sha256=hashes, input_bytes=size, prompt_tokens=total)
        if progress and (number % 1000 == 0 or number == len(rows)):
            progress(number, len(rows))
