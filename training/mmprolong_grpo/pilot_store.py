"""Durable per-question checkpoints and strict, ordered rollout export."""

import hashlib
import json
import os
from collections import Counter
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from .structure.measure import MODEL, file_sha
from .throughput import inputs
from .throughput.bench import validate
from .throughput.inputs import N


def digest(obj):
    data = json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(data.encode()).hexdigest()


@contextmanager
def atomic(path):
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8") as out:
        yield out
        out.flush()
        os.fsync(out.fileno())
    temp.replace(path)


def save(path, obj):
    with atomic(path) as out:
        print(json.dumps(obj, ensure_ascii=False, allow_nan=False), file=out)


def identity(rows, meta):
    body = inputs.request(rows[0], "pilot")
    params = {k: v for k, v in body.items() if k not in {"model", "messages", "seed"}}
    index = MODEL / "model.safetensors.index.json"
    weights = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    config = {
        "model": str(MODEL),
        "vllm": version("vllm"),
        "dtype": "bfloat16",
        "model_files": {
            p: file_sha(MODEL / p)
            for p in (
                "model.safetensors.index.json",
                "config.json",
                "preprocessor_config.json",
            )
        },
        "weights": {
            p: [(MODEL / p).stat().st_size, (MODEL / p).stat().st_mtime_ns]
            for p in weights
        },
        "sampling": params,
        "seed_policy": "row.seed + choice.index",
        "inputs_code": file_sha(Path(inputs.__file__)),
        **{
            k: meta[k]
            for k in ("prompt_sha", "template_sha", "tokenizer_sha", "pilot_sha")
        },
    }
    sampling_sha = digest(config)
    return {
        **config,
        "sampling_sha": sampling_sha,
        "run_id": "mmprolong-image-" + sampling_sha[:20],
    }


def _variant(row):
    # Only the original T1 manifests omitted both labels.
    legacy = "variant" not in row and "answerable" not in row
    variant = "T1" if legacy else row.get("variant")
    if (
        variant not in ("T1", "U")
        or (not legacy and row.get("answerable") is not (variant == "T1"))
        or ("kind" in row and (row["kind"] == "unanswerable") != (variant == "U"))
    ):
        raise ValueError(f"Invalid variant/answerable labels for {row['qid']}")
    return variant


class Store:
    def __init__(self, root, rows, config):
        for row in rows:
            _variant(row)
        self.root = root
        self.rows = rows
        self.config = config
        self.dir = root / "questions"
        self.manifest = root / "manifest.json"
        self.final = root / "rollouts.jsonl"
        self.done = root / "DONE"
        if self.manifest.exists():
            if json.loads(self.manifest.read_text()) != config:
                raise ValueError(
                    "Frozen pilot, model, or sampling configuration changed. Refusing to mix runs."
                )
        elif self.dir.exists() or self.done.exists() or self.final.exists():
            raise ValueError("Output lacks its original manifest")

    def initialize(self):
        if not self.manifest.exists():
            save(self.manifest, self.config)
        self.dir.mkdir(exist_ok=True)

    def path(self, i):
        return self.dir / f"{i:04d}.json"

    def keys(self, i):
        r = self.rows[i]
        variant = _variant(r)
        input_sha = digest(
            [
                self.config["prompt_sha"],
                self.config["template_sha"],
                r["question"],
                r["pages"],
                r["image_sha256"],
            ]
        )
        uid = digest(
            [
                self.config["pilot_sha"],
                r["qid"],
                variant,
                r["pages"],
                input_sha,
                r["ref_sha"],
            ]
        )
        return {
            "row": i,
            "qid": r["qid"],
            "ref_sha": r["ref_sha"],
            "variant": variant,
            "input_sha": input_sha,
            "variant_uid": uid,
            "run_id": self.config["run_id"],
            "sampling_sha": self.config["sampling_sha"],
            "answerable": variant == "T1",
            "seed": r["seed"],
        }

    def commit(self, i, gpu, alias, reply, latency):
        stats = validate(reply, alias)
        if not isinstance(reply.get("id"), str) or not reply["id"]:
            raise ValueError("missing vLLM response ID")
        row = {
            **self.keys(i),
            "gpu": gpu,
            "server": alias,
            "latency_s": latency,
            "response": reply,
        }
        path = self.path(i)
        if path.exists():
            raise FileExistsError(path)
        save(path, {"record": row, "sha": digest(row)})
        return stats

    def read(self, i):
        wrapper = json.loads(self.path(i).read_text())
        row = wrapper["record"]
        if digest(row) != wrapper["sha"] or any(
            row[k] != v or type(row[k]) is not type(v) for k, v in self.keys(i).items()
        ):
            raise ValueError(f"Checkpoint mismatch at question {i}")
        validate(row["response"], row["server"])
        return row

    def pending(self):
        paths = set(self.dir.glob("*.json"))
        todo = []
        for i in range(len(self.rows)):
            p = self.path(i)
            if p not in paths:
                todo.append(i)
            else:
                self.read(i)
                paths.remove(p)
        if paths:
            raise ValueError("Unexpected extra question files")
        if self.done.exists() and (
            todo
            or not self.final.exists()
            or file_sha(self.final) != json.loads(self.done.read_text())["rollouts_sha"]
        ):
            raise ValueError("Invalid completion marker or changed export")
        return todo

    def export(self):
        ids = set()
        reasons = Counter()
        by_gpu = Counter()
        with atomic(self.final) as out:
            for i, item in enumerate(self.rows):
                record = self.read(i)
                reply = record["response"]
                if reply["id"] in ids:
                    raise ValueError("repeated vLLM response ID")
                ids.add(reply["id"])
                by_gpu[record["gpu"]] += 1
                for c in sorted(reply["choices"], key=lambda c: c["index"]):
                    slot = c["index"]
                    reasons[c["finish_reason"]] += 1
                    draw = {
                        **self.keys(i),
                        "draw_id": slot,
                        "sample_seed": item["seed"] + slot,
                        "request_id": reply["id"],
                        "gpu": record["gpu"],
                        "server": record["server"],
                        "pages": item["pages"],
                        "finish_reason": c["finish_reason"],
                        "is_truncated": c["finish_reason"] == "length",
                        "completion": c["message"]["content"],
                    }
                    print(
                        json.dumps(draw, ensure_ascii=False, allow_nan=False), file=out
                    )
            if len(ids) != len(self.rows) or reasons.total() != len(self.rows) * N:
                raise ValueError("Incomplete export")
        result = {
            "questions": len(ids),
            "rollouts": reasons.total(),
            "finish_reasons": dict(reasons),
            "questions_per_gpu": dict(by_gpu),
            "rollouts_sha": file_sha(self.final),
        }
        save(self.done, result)
        return result
