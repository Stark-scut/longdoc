"""Read-only checks for training artifacts, also used before continuing a checkpoint."""

import json
import math
from collections import Counter
from statistics import mean

from agent.logging import read, sha
from training.docscope_grpo import structured_judge
from training.docscope_grpo.lora_checks import check_step
from training.reasoner_rl.docscope import lines

from .data import BATCH
from .reward import joint_batch
from .session import f2


def check_inputs(root, run):
    if any(sha(root / name) != digest for name, digest in run["inputs"].items()):
        raise ValueError("Input rows, references or page manifest changed")


def train_world(run):
    # Early two-rank runs did not always record training devices.
    devices = run.get("devices", {}).get("train", [0, 1])
    if len(devices) not in (2, 4) or len(set(devices)) != len(devices):
        raise ValueError("Expected two or four distinct Locator training devices")
    return len(devices)


def checkpoint(path, identity, *, expected_world=None):
    root = path.parent.parent
    run = read(root / "run.json")
    if run["identity"] != identity:
        raise ValueError("Checkpoint data, model, code or package versions changed")
    world = train_world(run)
    if expected_world is not None and expected_world != world:
        raise ValueError(f"Cannot restore a {world}-rank ZeRO-2 checkpoint on {expected_world} ranks")
    check_inputs(root, run)
    step = read(path / "trainer_state.json")["global_step"]
    tag = f"global_step{step}"
    if (
        path.name != f"checkpoint-{step}"
        or not run["start"] < step <= run["steps"]
        or (path / "latest").read_text().strip() != tag
    ):
        raise ValueError("Checkpoint step / DeepSpeed tag mismatch")
    files = [
        "adapter_config.json",
        "adapter_model.safetensors",
        *(f"rng_state_{i}.pth" for i in range(world)),
    ]
    shards = list((path / tag).glob("*optim_states.pt"))
    model = list((path / tag).glob("*model_states.pt"))
    if (
        len(shards) != world
        or (
            "train" in run.get("devices", {})
            and not all(
                any(p.name.endswith(f"zero_pp_rank_{i}_mp_rank_00_optim_states.pt") for p in shards)
                for i in range(world)
            )
        )
        or not model
        or any(
            not p.is_file() or p.stat().st_size == 0 for p in [*shards, *model, *(path / f for f in files)]
        )
    ):
        raise ValueError("Missing ZeRO-2, LoRA or RNG state")
    event = next((e for e in lines(path.parent / "probe.jsonl") if e["step"] == step), None)
    if not event:
        raise ValueError("Missing checkpoint probe")
    check_step(event, BATCH, world)
    return step, event["ranks"][0]["after"]


def submission_metrics(samples, details, refs):
    """Count only the rewarded policy submission. Unknown initial rankings do not count as misses."""
    count = len(samples)
    submitted = full = missed = recovered = 0
    for t, detail in zip(samples, details, strict=True):
        gold = set(refs[t["qid"]])
        submitted += detail["source"] is not None
        complete = gold.issubset(detail["pages"])
        full += complete
        if t.get("searches") and not gold.issubset(t["searches"][0]):
            missed += 1
            recovered += complete

    def page_count(key):
        values = [len(set(t[key])) for t in samples if t.get(key) is not None]
        return mean(values) if values else None

    return {
        "with_policy_submission": submitted,
        "policy_submission_rate": submitted / count,
        "policy_full_submission_count": full,
        "policy_full_submission_rate": full / count,
        "initial_search_incomplete": missed,
        "policy_recovered_after_initial_miss": recovered,
        "policy_recovery_rate": recovered / missed if missed else None,
        "context_limit_rate": sum(t.get("stop") == "context_limit" for t in samples) / count,
        "mean_read_pages": page_count("read"),
        "mean_stored_pages": page_count("stored"),
    }


def check_rewards(root, run, samples, rewards):
    refs = read(root / "gold.json")
    summary = {}
    if run.get("reward_mode") == "joint_v1":
        # Reconstruct the answer and pages from each submitted call. Never
        # trust the recorded breakdown, or request a new verdict on replay.
        judge = structured_judge.from_env(None, root)
        details = joint_batch(samples, refs, read(root / "answers.json"), judge)
        for t, detail in zip(samples, details, strict=True):
            if t.get("reward_detail") != detail:
                raise ValueError(f"Incorrect joint reward detail for {t['request_id']}")
        expected = [d["score"] for d in details]
        summary.update(
            mean_answer_score=mean(d["answer_score"] for d in details),
            mean_page_f2=mean(d["page_f2"] for d in details),
            **submission_metrics(samples, details, refs),
        )
    else:
        expected = [f2(t["submitted"], refs[t["qid"]]) for t in samples]
    if any(not math.isclose(r, e, abs_tol=1e-6) for r, e in zip(rewards, expected, strict=True)):
        raise ValueError("Incorrect trajectory reward in trainer")
    return {"mean_reward": mean(expected), **summary}


def check(root):
    run = read(root / "run.json")
    world = train_world(run)
    trainer = root / "trainer"
    ckpt = trainer / f"checkpoint-{run['steps']}"
    checkpoint(ckpt, run["identity"])
    events = list(lines(trainer / "probe.jsonl"))
    if [e["step"] for e in events] != list(range(run["start"] + 1, run["steps"] + 1)):
        raise ValueError("Incomplete optimizer step sequence")
    losses = {
        row["step"]: row["loss"]
        for row in read(ckpt / "trainer_state.json")["log_history"]
        if "loss" in row
    }
    if any(e["step"] not in losses or not math.isfinite(losses[e["step"]]) for e in events):
        raise ValueError("Missing or nonfinite trainer loss")
    records = list(lines(root / "fixed.jsonl"))
    previous = run["adapter_before"]
    mixed = updates = 0
    sent, probes, seen = set(), set(), set()
    previous_pair = None
    observed_sync = 0
    replicas = len(run["devices"]["rollout"])
    samples, rewards = [], []
    for event in events:
        mixed += check_step(event, BATCH, world)
        ranks = event["ranks"]
        rank = ranks[0]
        if previous and rank["before"] != previous:
            raise ValueError("Broken LoRA chain at step " + str(event["step"]))
        previous = rank["after"]
        updates += int(rank["before"] != previous)
        if not all(r["backend"] == "zero2" and r["gc"] and r["sent"] == rank["sent"] for r in ranks):
            raise ValueError("Inconsistent merged policy or trainer settings")
        sent.add(rank["sent"])
        signals = set()
        for r in ranks:
            for row, reward, t in zip(r["rows"], r["rewards"], r["trajectories"], strict=True):
                if (
                    t["request_id"] in seen
                    or t["qid"] != json.loads(records[row]["solution"])["qid"]
                    or t["replica"] != len(samples) % 4
                ):
                    raise ValueError("Repeated or misplaced trajectory")
                seen.add(t["request_id"])
                probe = t["probe"]
                if isinstance(probe, str):  # earlier single-server records
                    probe = [probe]
                if len(probe) != replicas or not all(probe):
                    raise ValueError("Missing rollout replica probe")
                signals.add(tuple(probe))
                samples.append(t)
                rewards.append(reward)
        if len(signals) != 1:
            raise ValueError("Mixed rollout batches")
        probes.update(signals)
        pair = (rank["sent"], *next(iter(signals)))
        if previous_pair and all(a != b for a, b in zip(pair, previous_pair, strict=True)):
            observed_sync += 1
        previous_pair = pair
    if mixed and not updates:
        raise ValueError("No LoRA update despite varying group rewards")
    seconds = sum(e["wall_s"] for e in events)
    counts = Counter(t["stop"] for t in samples)
    submitted = sum(bool(t["submitted"]) for t in samples)
    images = sum(bool(t["page_ids"]) for t in samples)
    metrics = check_rewards(root, run, samples, rewards)
    if run.get("reward_mode") == "joint_v1":
        metrics["mixed_group_rate"] = mixed / (len(events) * (BATCH // 4))
    verified = bool(
        mixed and updates and observed_sync and images and metrics.get("with_policy_submission", submitted)
    )
    return {
        "status": "verified" if verified else "inconclusive",
        "steps": len(events),
        "mixed_groups": mixed,
        "changed_adapters": updates,
        "merged_weight_versions": len(sent),
        "server_probe_versions": len(probes),
        "observed_policy_changes": observed_sync,
        **metrics,
        "trajectories": len(samples),
        "with_images": images,
        "with_reasoner_submission": submitted,
        "stop_reasons": dict(counts),
        "mean_actions": mean(t["num_turns"] for t in samples),
        "action_tokens_per_second": sum(a["length"] for t in samples for a in t["turns"]) / seconds,
        "mean_step_seconds": seconds / len(events),
        "peak_train_mib": max(r["peak_alloc_mib"] for e in events for r in e["ranks"]),
        "checkpoint": str(ckpt),
    }
