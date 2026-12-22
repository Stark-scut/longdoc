"""Publish one CPU-merged Locator policy shared by the Agent's vLLM replicas."""

import fcntl
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import safe_open

from agent.config import ROOT
from agent.logging import atomic, read, sha

# The existing CPU exporter and its sibling scripts use script-local imports.
_DIRECT_QA = str(ROOT / "evaluations/direct_qa")
sys.path.insert(0, _DIRECT_QA)
try:
    import run_grpo_598 as export
finally:
    sys.path.remove(_DIRECT_QA)

BASE = export.BASE


def _source(checkpoint):
    root = checkpoint.parent.parent
    run = read(root / "run.json")
    report = read(root / "summary.json")
    step = read(checkpoint / "trainer_state.json")["global_step"]
    adapter = read(checkpoint / "adapter_config.json")
    if (
        report.get("status") != "verified"
        or run.get("reward_mode") != "joint_v1"
        or run["steps"] != step
        or report["steps"] != step - run["start"]
        or checkpoint != root / "trainer" / f"checkpoint-{step}"
        or Path(report["checkpoint"]).resolve() != checkpoint
        or read(checkpoint / "args.json")["reward_funcs"] != ["locator_joint_v1"]
    ):
        raise ValueError(f"Expected a verified final Locator checkpoint at {checkpoint}")
    with safe_open(checkpoint / "adapter_model.safetensors", framework="np") as weights:
        keys = weights.keys()
        if any(not key.startswith("base_model.model.model.language_model.") for key in keys):
            raise ValueError("Expected Locator LoRA tensors in the language model only")
    models = export.gold.checkpoints(BASE, checkpoint)
    if adapter["r"] != 16 or adapter["lora_alpha"] != 32 or models["lora"]["pairs"] != 248:
        raise ValueError("Unexpected Qwen3.5-9B Locator LoRA configuration")
    metadata = {
        p.name: sha(p)
        for p in BASE.iterdir()
        if p.suffix in {".json", ".jinja", ".txt"} and p.name != "model.safetensors.index.json"
    }
    return dict(models, step=step, training_identity=run["identity"], metadata=metadata)


def _inventory(view, source):
    # Check both the preserved base metadata and the merged HF weight inventory.
    for name, digest in source["metadata"].items():
        if sha(view / name) != digest:
            raise ValueError(f"Changed Locator metadata: {name}")
    shapes, weights = export.gold.weights(view)
    if shapes != export.gold.reasoner_shapes(export.gold.weights(BASE)[0]):
        raise ValueError(f"Unexpected merged Locator architecture at {view}")
    return {"index": weights["index"], "files": weights["files"]}


def prepare_locator(checkpoint: Path, dest: Path, *, dry_run: bool) -> dict:
    """Validate the source and any cached model. Dry runs never create files."""
    checkpoint = checkpoint.resolve()
    dest = dest.resolve()
    source = _source(checkpoint)

    def check_cache():
        policy = read(dest / "policy.json")
        if policy.get("source") != source or policy.get("merged") != _inventory(dest, source):
            raise ValueError(f"Stale Locator model cache at {dest}")

    if dest.exists():
        check_cache()
    elif not dry_run:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with (dest.parent / f".{dest.name}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if dest.exists():
                check_cache()
                return source
            # Stage on the destination filesystem so a failed CPU merge cannot
            # leave a partially populated model directory for a later launch.
            with TemporaryDirectory(dir=dest.parent) as tmp:
                view, merged_from = export.policy("lora", checkpoint, queue=Path(tmp))
                if merged_from != {key: source[key] for key in ("base", "lora")}:
                    raise ValueError("Locator checkpoint changed during model preparation")
                atomic(view / "policy.json", {"source": source, "merged": _inventory(view, source)})
                view.rename(dest)
    return source
