"""Adapt PaddleOCR 1.8 gold pages to the same block and crop format as 1.5."""
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / "aaai_commit/data/mmlongbench"
OUTPUT = ROOT / "output/mmlongbench"
CACHE = OUTPUT / "gold_paddle18_inputs"
SAMPLES = OUTPUT / "qwen35_gold_ocr_crops/answerable_samples.json"
VISUAL = {"image", "chart", "table"}


def save_crop(image, block, target):
    # Match the observed 1.5 padding: relative to the table or to the full page.
    x, y, u, v = block["bbox"]
    w, h = image.size
    table = block["label"] == "table"
    if table:
        dx, dy = round(.04 * (u - x)), round(.04 * (v - y))
    else:
        dx, dy = int(.04 * w), int(.04 * h)
    crop = image.crop((max(0, x - dx), max(0, y - dy), min(w, u + dx), min(h, v + dy)))
    if not table:
        crop.thumbnail((768, 768), Image.Resampling.LANCZOS)
    crop.save(target, quality=90)


def prepare(key, dest):
    doc, index = key
    source = DATA / "paddleocr18" / doc / f"{doc}_{index}_res.json"
    parsed = json.loads(source.read_text())
    if parsed["page_index"] != index or Path(parsed["input_path"]).stem != doc:
        raise ValueError(f"Unexpected page identity in {source}")
    page = DATA / "images" / doc / f"page_{index}.png"
    blocks = []
    with Image.open(page) as image:
        sx, sy = image.width / parsed["width"], image.height / parsed["height"]
        if abs(sx / sy - 1) > .005:
            raise ValueError(f"Aspect ratio mismatch for {page}")
        for b in parsed["parsing_res_list"]:
            box = [round(coord * scale) for coord, scale in zip(b["block_bbox"], (sx, sy, sx, sy), strict=True)]
            blocks.append(dict(block_id=b["block_id"], label=b["block_label"],
                               content=b["block_content"] or "", bbox=box))
        if len({b["block_id"] for b in blocks}) != len(blocks):
            raise ValueError(f"Duplicate block ID in {source}")
        visuals = [b for b in blocks if b["label"] in VISUAL]
        if visuals:
            folder = dest / "visual_crops" / doc
            folder.mkdir(parents=True, exist_ok=True)
            rgb = image.convert("RGB")
            for b in visuals:
                save_crop(rgb, b, folder / f"{page.name}_b{b['block_id']}.jpg")
    return {"image_path": str(page), "blocks": blocks}


def main():
    samples = json.loads(SAMPLES.read_text())
    pages = sorted({(Path(s["doc_id"]).stem, i) for s in samples for i in s["input_page_indices"]})
    counts = Counter()
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        dest = Path(tmp) / CACHE.name
        dest.mkdir()
        with (dest / "stage2_blocks_cache.jsonl").open("w") as out, ThreadPoolExecutor(4) as pool:
            for row in pool.map(lambda key: prepare(key, dest), pages):
                counts.update(b["label"] for b in row["blocks"] if b["label"] in VISUAL)
                print(json.dumps(row, ensure_ascii=False), file=out)
        dest.rename(CACHE)
    print(f"{len(samples)} questions, {len(pages)} pages, {dict(counts)} in {CACHE}")


if __name__ == "__main__":
    if CACHE.exists():
        raise SystemExit(f"Already prepared: {CACHE}")
    main()
