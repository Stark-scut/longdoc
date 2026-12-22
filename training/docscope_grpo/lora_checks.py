"""Validate actual rank-local samples, gradients and updates, without importing Torch."""

import math
from statistics import mean, median

# Diagnostic tolerance for BF16 reductions vs FP32 summation of eight microbatches.
MAX_RELATIVE_ERROR = 0.05


def check_step(event, batch, world):
    ranks, step = event["ranks"], event["step"]
    if [r["rank"] for r in ranks] != list(range(world)):
        raise ValueError("Incomplete rank data")
    for name in ("before", "grad_sha", "after"):
        if not all(r[name] for r in ranks) or len({r[name] for r in ranks}) != 1:
            raise ValueError(f"Step {step}: missing or mismatched {name} across ranks")
    for r in ranks:
        if "backend" in r:
            if r["backend"] == "zero2":
                if r["engine_steps"] != step or r["skipped_steps"]:
                    raise ValueError(f"Step {step}: unexpected ZeRO-2 update count")
            elif r["backend"] != "ddp" or r["ddp_world"] != world:
                raise ValueError(f"Step {step}: unexpected DDP group")
            if (
                not all(
                    math.isfinite(r[k])
                    for k in ("reference_norm", "relative_error", "local_sample_norm")
                )
                or r["relative_error"] > MAX_RELATIVE_ERROR
            ):
                raise ValueError(
                    f"Step {step}: sampled gradient differs from mean of local gradients, "
                    f"relative error {r['relative_error']:.4g}"
                )
            if not math.isclose(r["grad_norm"], ranks[0]["grad_norm"], rel_tol=1e-5):
                raise ValueError(f"Step {step}: discrepant global gradient norms")
        if r["sync_count"] != 1:
            raise ValueError("Expected one policy sync per optimizer step")
        if any(
            len(r[key]) != batch // world for key in ("rows", "advantages", "rewards")
        ):
            raise ValueError("Unexpected local batch size")
        if not all(
            math.isfinite(v) for v in [r["grad_norm"], *r["advantages"], *r["rewards"]]
        ):
            raise ValueError("Nonfinite gradient, reward or advantage")
    flat = [i for r in ranks for i in r["rows"]]
    if flat != [((step - 1) * batch + i) // 4 for i in range(batch)]:
        raise ValueError(f"Unexpected sample order at step {step}: {flat}")
    rewards = [v for r in ranks for v in r["rewards"]]
    adv = [v for r in ranks for v in r["advantages"]]
    mixed = 0
    for i in range(0, batch, 4):
        varying = len(set(rewards[i : i + 4])) > 1
        if varying != any(adv[i : i + 4]):
            raise ValueError("Reward and advantage group mismatch")
        mixed += varying
    if mixed and any(r["grad_norm"] <= 0 for r in ranks):
        raise ValueError(f"Step {step}: mixed rewards but zero gradient")
    return mixed


def performance(events, logs, batch, *, gpu_count=4):
    secs = sum(x["wall_s"] for x in events)
    completions = len(events) * batch
    tokens = sum(logs[x["step"] - 1]["completions/mean_length"] * batch for x in events)
    return {
        "steps": len(events),
        "seconds": secs,
        "median_step_s": median(e["wall_s"] for e in events),
        "groups": completions // 4,
        "completions": completions,
        "completions_per_s": completions / secs,
        "output_tokens_per_s": tokens / secs,
        "gpu_hours_per_1k": gpu_count * secs / 3600 * 1000 / completions,
        "mean_output_tokens": tokens / completions,
        "rank0_mean_host_s": {
            key: mean(e["ranks"][0]["host_s"][key] for e in events)
            for key in events[0]["ranks"][0]["host_s"]
        },
    }
