"""P4: repeat each T1 input in the matching Full-211 T2 slot."""
import argparse
from collections import Counter
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from agent.logging import atomic, read, sha
from training.reasoner_rl.docscope import jsonl, lines
from . import train

DEST = Path("/media/data4/leizh/docscope_grpo_pilot")
AUDIT_SHA = "f34b70f33a406931e62c873ff54c485f22aa264b404ddcb69d4725eb38121c6a"


def prepare(folder, ids):
    source = train.PILOT_211
    plan = read(source / "plan.json")
    if (sha(source / "fixed.jsonl") != plan["fixed_sha"]
            or sha(source / "fixed.audit.jsonl") != AUDIT_SHA
            or plan["fixed_sha"] != sha(train.OUT / "train.jsonl")):
        raise ValueError("Full-211 schedule or input changed")
    prior = read(source / "full/pilot.json")["command"]
    expected = train.arguments("full", 211, source / "full", fixed_data=source / "fixed.jsonl")
    previous = read(source / "full/args.json")
    if (prior[prior.index("--rlhf_type"):] != expected or
            any(previous[k] != v for k, v in read(train.HERE / "full_fsdp2.json").items())):
        raise ValueError("Training arguments differ from Full-211")
    rows = list(lines(source / "fixed.jsonl"))
    audit = list(lines(source / "fixed.audit.jsonl"))
    t1 = {m["qid"]: i for i, m in enumerate(audit) if m["state"] == "T1"}
    if (len(t1) != 111 or len(rows) != 211 or
            Counter(m["state"] for m in audit) != {"T1": 111, "T2": 100}):
        raise ValueError("Expected 111 T1 and 100 T2 samples")
    indices, records = [], []
    for step, (row, meta) in enumerate(zip(rows, audit, strict=True), 1):
        i = t1[meta["qid"]]
        clean = rows[i]
        if (clean["solution"] != row["solution"] or audit[i]["pages"] != meta["gold"]
                or clean["messages"][0] != row["messages"][0]
                or clean["messages"][1]["content"].split("page_index=")[0] !=
                   row["messages"][1]["content"].split("page_index=")[0]
                or not set(clean["images"]) <= set(row["images"])
                or not all(Path(image).is_file() for image in clean["images"])):
            raise ValueError(f"Invalid T1 substitution at step {step}")
        indices.append(i)
        records.append(dict(audit[i], original_state=meta["state"], source_line=i + 1))
    if Counter(Counter(indices).values()) != {2: 100, 1: 11}:
        raise ValueError("Unexpected question frequencies")
    jsonl(folder / "fixed.jsonl", (rows[i] for i in indices))
    jsonl(folder / "fixed.audit.jsonl", records)
    plan.update(experiment="P4", devices={"full": ids}, states={"T1": 211},
                original_schedule=str(source), fixed_sha=sha(folder / "fixed.jsonl"),
                audit_sha=sha(folder / "fixed.audit.jsonl"))
    atomic(folder / "plan.json", plan)
    print("P4 verified: 111 questions, 100 repeated, 211 T1 groups, 844 completions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs=4, default=[4, 5, 6, 7])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if len(set(args.gpus)) != 4 or min(args.gpus) < 0:
        parser.error("Pass four distinct nonnegative GPU IDs")
    cmd = [sys.executable, "-B", "-u", "-m", "training.docscope_grpo.train", "full",
           "--gpus", ",".join(map(str, args.gpus)), "--steps", "211", "--comparison-dir"]
    if args.dry_run:
        with TemporaryDirectory() as tmp:
            prepare(Path(tmp), args.gpus)
            subprocess.run([*cmd, tmp, "--dry-run"], check=True, cwd=train.R)
        return
    folder = DEST / f"p4_full_t1_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
    folder.mkdir(parents=True, exist_ok=False)
    print("P4 output:", folder, flush=True)
    prepare(folder, args.gpus)
    os.execv(sys.executable, [*cmd, str(folder)])


if __name__ == "__main__":
    main()
