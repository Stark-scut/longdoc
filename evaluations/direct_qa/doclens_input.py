"""DocLens AnswerSampler layout for the existing gold-page experiment."""
import re
from pathlib import Path
from dataclasses import dataclass


@dataclass(frozen=True)
class DocLensPage:
    number: int  # PDF position, starting at one
    screenshot: Path
    markdown: str
    crops: tuple[Path, ...]


def from_page(page):
    """Keep the baseline OCR and visual inventory, including original table HTML."""
    lines, crops = [], []
    for block in page.blocks:
        value = block.get("content") or ""
        if value:
            prefix = {"doc_title": "# ", "paragraph_title": "## "}.get(block.get("label"), "")
            lines.append(prefix + value)
        crop = page.crops.get(str(block["block_id"]))
        if crop:
            crops.append(crop)
            lines.append(f"![](images/{crop.name})")
    return DocLensPage(page.index + 1, page.image, "\n\n".join(lines), tuple(crops))


def page_parts(pages, encode):
    parts = []
    for page in pages:
        parts.extend([
            {"type": "text", "text": f"---- Screenshot of page {page.number} ----\n"},
            encode(page.screenshot),
            {"type": "text", "text": f"---- Markdown of page {page.number} ----\n"},
            {"type": "text", "text": page.markdown},
            {"type": "text", "text": "---- Zoomed-in Figures and Charts of this page ----\n"},
        ])
        parts.extend(encode(path) for path in page.crops)
    return parts


def messages(parts, question, instruction):
    question = re.sub(r"page\s+(\d+)", r"the page with printed page number \1",
                      question.strip(), flags=re.IGNORECASE)
    tail = {"type": "text", "text": f"\n\n**Question**: {question}\n\n**Your Output**:"}
    return [{"role": "system", "content": instruction},
            {"role": "user", "content": [*parts, tail]}]
