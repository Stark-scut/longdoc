"""Reuse frozen Locator v1.1 verdicts and score only new answer requests."""

from pathlib import Path
from statistics import mean

from agent.logging import atomic, read

from . import run_locator_rl as rl


def verify(original: Path):
    """Validate the source and its entire Judge cache without writing or serving."""
    folder = original / "judge_v11"
    plan, cases, requests = rl.judge_plan(original)
    saved = read(folder / "plan.json")
    result = read(folder / "result.json")
    # A local server replaces the tunnel. The URL is absent from request IDs.
    if saved != dict(plan, base_url=saved["base_url"]) or result["plan"] != saved:
        raise ValueError("Original Judge inputs or generation settings changed")
    if read(original / "official.json")["merged_sha"] != plan["source_sha256"]:
        raise ValueError("Original official scores refer to different inputs")
    cache = {}
    for key, (_, size) in requests.items():
        record = read(folder / "cache" / f"{key}.json")
        fields = rl.scoring.v11.parse_verdict(record["attempts"][-1]["raw"], size)
        if record["request_id"] != key or any(record[k] != v for k, v in fields.items()):
            raise ValueError(f"Invalid original Judge verdict {key}")
        cache[key] = record
    scores = [cache[c["request_id"]]["score"] if c["request_id"] else 0.0 for c in cases]
    if round(100 * mean(scores), 3) != result["metrics"]["judge_mean"]:
        raise ValueError("Original Judge mean differs from cached verdicts")
    return {c["id"]: c for c in cases}, cache


def _metrics(root):
    official = read(root / "official.json")["metrics"]
    judge = read(root / "judge_v11/result.json")["metrics"]
    return dict(official, judge_pct=judge["judge_mean"])


def finish(original: Path, corrected: Path, targets: set[int], cfg: dict):
    original, corrected = original.resolve(), corrected.resolve()
    if corrected.is_relative_to(original) or original.is_relative_to(corrected):
        raise ValueError("Use separate directories for original and corrected results")
    old, cache = verify(original)
    plan, cases, requests = rl.judge_plan(corrected)
    if not targets <= old.keys() or {c["id"] for c in cases} != old.keys():
        raise ValueError("Unexpected retry cohort")
    for case in cases:
        if case["id"] not in targets and case != old[case["id"]]:
            raise ValueError(f"Unselected Judge case changed: {case['id']}")

    folder = corrected / "judge_v11"
    if folder.is_symlink() or (folder / "cache").is_symlink():
        raise ValueError("The retry needs its own Judge output and cache directories")
    if (folder / "plan.json").exists() and read(folder / "plan.json") != plan:
        raise ValueError("Different Judge plan already present in corrected output")
    # Seed this run before rl.finish tries the older LoRA-962 baseline cache.
    shared = requests.keys() & cache.keys()
    for key in shared:
        path = folder / "cache" / f"{key}.json"
        if not path.exists():
            atomic(path, cache[key])
        elif read(path) != cache[key]:
            raise ValueError(f"Conflicting Judge verdict {key}")
    rl.finish(corrected, cfg)
    before, after = _metrics(original), _metrics(corrected)
    delta = {k: round(after[f"{k}_pct"] - before[f"{k}_pct"], 6) for k in ("acc", "f1", "judge")}
    atomic(
        corrected / "before_after.json",
        {
            "before": before,
            "after": after,
            "delta_pp": delta,
            "retried": len(targets),
            "retained": len(old) - len(targets),
            "reused_original_judge_requests": len(shared),
        },
    )
