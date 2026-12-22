"""Evidence-page OCR/crop inputs, using the same Page.parts renderer as Reasoner."""
import hashlib
import json
from pathlib import Path
import re
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from agent.documents import Page
from agent.logging import fingerprint, image_part


def evidence_parts(parts):
    """Represent the ordered text and image bytes without keeping base64 payloads."""
    normalized = []
    for part in parts:
        if part['type'] == 'text':
            normalized.append(('text', part['text']))
            continue
        if part['type'] != 'image_url':
            raise ValueError(f"Unexpected evidence part type: {part['type']}")
        url = part['image_url']['url']
        source = getattr(url, 'source', None)
        if source:
            digest = source['sha256']
        else:
            match = re.fullmatch(r'asset://([0-9a-f]{64})\.[^/]+', url)
            if not match:
                raise ValueError('Reasoner trace lacks a content-addressed image reference')
            digest = match[1]
        normalized.append(('image', digest))
    return normalized


class EvidenceInput:
    def __init__(self, page_sets, blocks, crop_root, *, doclens=False):
        self.doclens = doclens
        self.blocks_path = Path(blocks).resolve()
        self.crop_root = Path(crop_root).resolve()
        if not self.crop_root.is_dir():
            raise ValueError(f"Missing crop root: {self.crop_root}")
        wanted = {(path.parent.name, int(path.stem.split('_')[-1])): path
                  for paths in page_sets for path in paths}
        records = {}
        digest = hashlib.sha256()
        with self.blocks_path.open('rb') as stream:
            for line in stream:
                digest.update(line)
                if not line.strip():
                    continue
                row = json.loads(line)
                image = Path(row['image_path'])
                match = re.fullmatch(r'page_(\d+)\.[A-Za-z]+', image.name)
                if not match:
                    continue
                key = (image.parent.name, int(match[1]))
                if key not in wanted:
                    continue
                if key in records and records[key] != row['blocks']:
                    raise ValueError(f'Conflicting OCR page: {key}')
                records[key] = row['blocks']
        missing = sorted(set(wanted) - records.keys())
        if missing:
            raise ValueError(f'Missing OCR records for selected evidence pages: {missing[:10]}')
        self.pages = {}
        for (doc, index), path in wanted.items():
            crops = {}
            for block in records[(doc, index)]:
                block_id = str(block.get('block_id'))
                matches = sorted(p for p in (self.crop_root / doc).glob(path.name + '_b' + block_id + '.*')
                                 if p.is_file())
                if matches:
                    crops[block_id] = matches[0]
            self.pages[path] = Page(index, path, records[(doc, index)], crops)
        self.lock = threading.Lock()
        images = sorted({p for paths in page_sets for p in self.image_paths(paths)})
        inventory = [[str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns] for p in images]
        self.metadata = {'mode': 'gold-pages-ocr-crops-v1', 'blocks': str(self.blocks_path),
                         'blocks_sha256': digest.hexdigest(), 'crop_root': str(self.crop_root),
                         'image_inventory_sha256': hashlib.sha256(json.dumps(inventory).encode()).hexdigest()}

        if doclens:
            self.metadata["mode"] = "gold-doclens-paddle-blocks-v1"

    def doclens_parts(self, paths, encode):
        from doclens_input import from_page, page_parts
        return page_parts((from_page(self.pages[path]) for path in paths), encode)

    def image_paths(self, paths):
        images = []
        for path in paths:
            page = self.pages[path]
            images.append(path)
            images.extend(page.crops[str(block.get('block_id'))] for block in page.blocks
                          if str(block.get('block_id')) in page.crops)
        return tuple(images)

    def content(self, paths):
        # Page.parts uses Agent's image cache; serialize construction across evaluator threads.
        with self.lock:
            for path in self.image_paths(paths):
                if not path.is_file():
                    raise ValueError(f'Selected evidence image disappeared: {path}')
            if self.doclens:
                return self.doclens_parts(paths, image_part)
            return [part for path in paths for part in self.pages[path].parts()]

    def verify_replay(self, samples, page_sets):
        cached = {}
        checked = 0
        for sample, paths in zip(samples, page_sets):
            source = sample.get('reasoner_request')
            if source is None:
                continue
            parts = []
            for path in paths:
                if path not in cached:
                    cached[path] = evidence_parts(self.content((path,)))
                parts.extend(cached[path])
            if fingerprint(parts) != source['evidence_sha256']:
                raise ValueError(f"Evidence differs from the logged Reasoner request for benchmark "
                                 f"sample {sample['benchmark_sample_index']} (page images, OCR or crops)")
            checked += 1
        return checked

    def describe(self, paths):
        images = self.image_paths(paths)
        return {'mode': self.metadata['mode'], 'page_indices': [self.pages[p].index for p in paths],
                'page_count': len(paths), 'image_count': len(images), 'crop_count': len(images) - len(paths),
                'ocr_block_count': sum(len(self.pages[p].blocks) for p in paths),
                'images': [str(p.resolve()) for p in images]}

    def text_bytes(self, paths):
        if self.doclens:
            return sum(len(part["text"].encode()) for part in
                       self.doclens_parts(paths, lambda _: None) if part)
        return sum(len(f"page_index={self.pages[p].index} block_id={b.get('block_id')} "
                       f"label={b.get('label', 'text')}\n{b.get('content') or ''}".encode('utf-8'))
                   for p in paths for b in self.pages[p].blocks)
