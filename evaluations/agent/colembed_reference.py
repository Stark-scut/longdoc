"""NVIDIA Transformers query encoding and scoring over the existing page index."""

from collections import OrderedDict
from pathlib import Path

from agent.documents import doc_key
from agent.retrieval import load_index, verify_manifest_images
from .encode_colembed_pages import ROOT, model_identity


NVIDIA_INDEX = ROOT / "output/agent/indexes/nemotron_colembed_vl_4b_v2"


def load_reference_index(index_dir, inventory):
    manifest = load_index(index_dir, backend="transformers")
    verify_manifest_images(manifest, inventory)
    return manifest


class NvidiaColEmbed:
    def __init__(self, index_dir, manifest, *, cache_bytes=0, model_dir=None):
        import torch
        from transformers import AutoModel

        expected = manifest["model"]
        if model_dir is None:
            model_dir = Path(expected["path"])
        else:
            model_dir = Path(model_dir).resolve()
            expected = {**expected, "path": str(model_dir)}
        identity = model_identity(model_dir)
        if any(identity[key] != value for key, value in expected.items()):
            raise ValueError(f"Model differs from the Transformers page index: {model_dir}")
        if not torch.cuda.is_available():
            raise ValueError("NVIDIA ColEmbed requires a visible CUDA GPU")
        self.model = AutoModel.from_pretrained(
            model_dir, local_files_only=True, trust_remote_code=True, device_map="cuda",
            dtype=torch.bfloat16, attn_implementation=manifest["attn_implementation"],
        ).eval()
        self.index_dir = index_dir
        self.manifest = manifest
        self.cache_bytes = cache_bytes
        self.cache_size = 0
        self.cache = OrderedDict()

    def page_vectors(self, doc):
        from safetensors import safe_open

        if doc in self.cache:
            self.cache.move_to_end(doc)
            return self.cache[doc][:2]
        entry = self.manifest["documents"][doc]
        path = self.index_dir / entry["embedding_file"]
        with safe_open(path, framework="pt", device="cpu") as source:
            metadata = source.metadata() or {}
            if metadata.get("doc_id") != doc or metadata.get("index_id") != self.manifest["index_id"]:
                raise ValueError(f"Incorrect Transformers page shard: {path}")
            pages = source.get_tensor("page_indices").tolist()
            vectors = source.get_tensor("embeddings")
        expected = [page["page_index"] for page in entry["pages"]]
        if (pages != expected or vectors.ndim != 3 or vectors.shape[0] != len(expected) or
                vectors.shape[1] == 0 or vectors.shape[2] != self.manifest["model"]["embedding_dim"]):
            raise ValueError(f"Invalid Transformers page embeddings: {path}")
        vectors = vectors.float()
        size = vectors.numel() * vectors.element_size()
        if size <= self.cache_bytes:
            while self.cache_size + size > self.cache_bytes:
                _, (_, _, removed) = self.cache.popitem(last=False)
                self.cache_size -= removed
            vectors = vectors.to(self.model.device)
            self.cache[doc] = (pages, vectors, size)
            self.cache_size += size
        return pages, vectors

    def rank(self, doc_id, queries, query_batch_size):
        import torch

        pages, vectors = self.page_vectors(doc_key(doc_id))
        with torch.inference_mode():
            encoded = self.model.forward_queries(queries, batch_size=query_batch_size)
            # Match the stored page vectors' FP32 precision for the official MaxSim routine.
            scores = self.model.get_scores(encoded.float(), vectors, batch_size=16)
        if tuple(scores.shape) != (len(queries), len(pages)) or not torch.isfinite(scores).all():
            raise ValueError(f"Invalid NVIDIA ColEmbed scores for {doc_id}")
        return [sorted(zip(pages, row), key=lambda item: (-item[1], item[0]))
                for row in scores.tolist()]
