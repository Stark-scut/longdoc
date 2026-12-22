"""Document grouping, release validation, and source-only risk markers."""

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import combinations

from ..reward_v3.scoring import clean_text

# Publicly discussed cases and known regression fixtures, scoped to SOURCE_SHA.
REVIEWED = {
    0,
    24,
    779,
    2758,
    3331,
    5335,
    9065,
    9845,
    14355,
    25338,
    27121,
    31542,
    36632,
    39864,
    41032,
    42779,
    45145,
    57502,
    68199,
    68986,
    69598,
    77748,
    82670,
    83289,
    83567,
    83762,
    83807,
    90323,
}
SEED = "20261221"
HINT = re.compile(r"\bpages?\s*\d+", re.IGNORECASE)
EMAIL = re.compile(r"[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}")
UNSAFE = re.compile(
    r"[\ufffd\ue000-\uf8ff\u202a-\u202e\u2066-\u2069]|\(cid:\d+\)|\\(?:x[0-9a-f]{2}|u00[0-1][0-9a-f])",
    re.IGNORECASE,
)
EXHAUSTIVE = re.compile(
    r"\b(?:throughout|across|in|from|of)\s+(?:the\s+)?(?:entire|whole|full)\s+(?:paper|article|document|manuscript|text)\b",
    re.IGNORECASE,
)
NUMBER = re.compile(r"(?<!\w)\d{1,8}(?:\.\d+)?(?!\w)")


def norm(s):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


def split_for(group):
    n = int.from_bytes(hashlib.sha256(f"{SEED}|{group}".encode()).digest(), "big") % 100
    return "train" if n < 90 else ("dev" if n < 95 else "blind")


def near_titles(docs):
    """Jaccard >= .80. A shared rare prefix is necessary under this threshold."""
    tokens = {k: set(norm(d["source_title"]).split()) for k, d in docs.items()}
    freq = Counter(t for words in tokens.values() for t in words)
    index = defaultdict(list)
    for k, words in tokens.items():
        if not words:
            continue
        prefix = sorted(words, key=lambda w: (freq[w], w))[
            : len(words) - math.ceil(0.8 * len(words)) + 1
        ]
        for other in sorted({j for w in prefix for j in index[w]}):
            rhs = tokens[other]
            if min(len(words), len(rhs)) < 0.8 * max(len(words), len(rhs)):
                continue
            if 5 * len(words & rhs) >= 4 * len(words | rhs):
                yield (other, k)
        for w in prefix:
            index[w].append(k)


def group_documents(docs):
    parent = {k: k for k in docs}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    sources = {}
    for k, doc in docs.items():
        url = doc["source_url"].strip().lower().rstrip("/")
        arxiv = re.search(
            r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?$", url
        )
        doi = re.search(r"(10\.\d{4,9}/[^\s?#]+)", url)
        keys = [doc["context_sha256"], url]
        if arxiv:
            keys.append("arxiv:" + arxiv[1])
        if doi:
            keys.append("doi:" + doi[1])
        for key in filter(None, keys):
            a, b = root(k), root(sources.setdefault(key, k))
            parent[max(a, b)] = min(a, b)
    return {k: root(k) for k in docs}


def document_index(source):
    docs = {}
    with (source / "metadata/documents.jsonl").open() as f:
        for line in f:
            doc = json.loads(line)
            k = doc["document_id"]
            if k in docs or not k or len(doc["images"]) != doc["page_count"]:
                raise ValueError("bad document metadata")
            docs[k] = doc
    groups = group_documents(docs)
    near = list(near_titles(docs))
    risks = defaultdict(set)
    for a, b in near:
        risks[groups[a]].add("near_title")
        risks[groups[b]].add("near_title")
    for k, d in docs.items():
        if re.match(r"^\s*RETRACTED\b", d["source_title"], re.IGNORECASE):
            risks[groups[k]].add("retracted")
    viewed = set()
    qids = set()
    by_doc = Counter()
    frequency = Counter()
    with (source / "annotations/all.jsonl").open() as stream:
        for i, line in enumerate(stream):
            r = json.loads(line)
            if r["index"] != i or not r["id"] or r["id"] in qids:
                raise ValueError("unfrozen qid order or duplicate qid")
            qids.add(r["id"])
            doc = r["document_id"]
            if i in REVIEWED:
                viewed.add(groups[doc])
            text = norm(r["question"])
            by_doc[(doc, text)] += 1
            frequency[text] += 1
    return docs, groups, near, risks, viewed, by_doc, frequency


def possible_shortcut(row):
    """Conservative arithmetic hint, never interpreted as proof of leakage."""
    if row["kind"] != "reasoning" or row["answer_format"] not in {"Float", "Integer"}:
        return False
    text = re.sub(
        r"\b(?:pages?|tables?|fig(?:ure)?s?\.?|sections?|eq(?:uation)?s?\.?)\s*\d+(?:\.\d+)?(?:\s*(?:,|and|to|-)\s*\d+)*",
        "",
        row["question"],
        flags=re.IGNORECASE,
    )
    vals = [Decimal(s) for s in NUMBER.findall(text) if len(s) < 20]
    if not 2 <= len(vals) <= 8 or not re.fullmatch(
        r"[+-]?\d{1,12}(?:\.\d{1,12})?", row["answer"]
    ):
        return False
    target = Decimal(row["answer"])
    for a, b in combinations(vals, 2):
        if min(a, b) <= 1:
            continue
        if target in {a + b, a - b, b - a, a * b, a / b, b / a, a * b / 100}:
            return True
    return False


def checks(r, budget, doc, pages):
    if any(
        r[k] != doc[k]
        for k in ("document_id", "context_sha256", "page_count", "source_url", "images")
    ):
        return "document_mismatch"
    if type(r["answerable"]) is not bool or not pages:
        return "missing_pages"
    for indices in (r["evidence_pages"], r["related_context_pages"]):
        if not isinstance(indices, list) or any(
            type(p) != int or p < 0 or p >= r["page_count"] for p in indices
        ):
            return "page_index"
        if len(indices) != len(set(indices)):
            return "duplicate_page"
    if budget["page_error"]:
        return "webp_header"
    if any(not clean_text(v) or UNSAFE.search(v) for v in (r["question"], r["answer"])):
        return "unsafe_source_text"
    if EMAIL.search(r["answer"]):
        return "email"
    if len(pages) > 12 or budget["thumb_tokens"] > 8192:
        return "over_page_only_budget"
    return None


def review_reasons(r, budget, pages):
    reasons = []
    if len(pages) > 4:
        reasons.append("over_four_pages")
    fmt = r["answer_format"]
    if fmt == "String" and (r["kind"] != "single" or len(pages) != 1):
        reasons.append(
            "distributed_string"
            if r["kind"] == "multi_distributed"
            else "non_single_string"
        )
    if fmt in {"String", "List"} and budget["answer_tokens"] > (
        32 if fmt == "String" else 96
    ):
        reasons.append("long_reference")
    if r["answerable"] and EXHAUSTIVE.search(r["question"]):
        reasons.append("document_wide")
    if possible_shortcut(r):
        reasons.append("arithmetic_shortcut")
    return reasons
