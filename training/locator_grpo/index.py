"""Build the shared DocScope ColEmbed index on cn5, with one worker per requested GPU."""

import argparse
import fcntl
import os
import signal
import time
from pathlib import Path
from uuid import uuid4

from agent import launcher
from agent.logging import atomic, fingerprint, read
from agent.retrieval import load_index
from evaluations.agent.encode_colembed_pages import assign_documents
from training.docscope_grpo import hybrid_pair as pair
from training.docscope_grpo import index_docscope

from . import data


def remaining(plan, root):
    return {d: e for d, e in plan["documents"].items() if not index_docscope.valid_shard(plan, root, d)}


def worker(job):
    task = read(job)
    root = Path(task["root"])
    plan = read(root / "manifest.json")
    content = {k: v for k, v in plan.items() if k not in {"complete", "index_id"}}
    if plan["complete"] or plan["index_id"] != task["index_id"] or fingerprint(content) != task["index_id"]:
        raise ValueError("Worker received an inconsistent DocScope plan")
    pending = [(d, plan["documents"][d]) for d in task["docs"]]
    index_docscope.encode_documents(
        plan, Path(task["pack"]), root, Path(plan["model"]["path"]), task["batch"], pending
    )


def encode(plan, pack, root, shards, batch):
    logs = root / "logs" / uuid4().hex
    print(f"Worker logs: {logs}")
    jobs = {}
    todo = {d for docs in shards.values() for d in docs}
    total = len(plan["documents"])
    with launcher.interrupt_handler():
        try:
            for gpu, docs in shards.items():
                if not docs:
                    continue
                path = logs / f"gpu{gpu}.json"
                atomic(
                    path,
                    {
                        "root": str(root),
                        "pack": str(pack),
                        "index_id": plan["index_id"],
                        "docs": docs,
                        "batch": batch,
                    },
                )
                cmd = pair.PY + ["training.locator_grpo.index", "--worker", str(path)]
                jobs[gpu] = pair.start(cmd, [gpu], path.with_suffix(".log"))
            report = time.monotonic() + 15
            while True:
                codes = {gpu: p.poll() for gpu, p in jobs.items()}
                for gpu, code in codes.items():
                    if code:
                        raise RuntimeError(
                            f"GPU {gpu} exited with code {code}. See {logs / f'gpu{gpu}.log'}"
                        )
                if None not in codes.values():
                    break
                if time.monotonic() >= report:
                    todo = {d for d in todo if not index_docscope.valid_shard(plan, root, d)}
                    print(f"Indexed {total - len(todo)}/{total} PDFs")
                    report = time.monotonic() + 15
                time.sleep(1)
        except BaseException:
            with launcher.cleanup_guard():
                launcher.stop_groups(list(jobs.values()), signal.SIGTERM, 20)
            raise


def build(plan, pack, root, gpu_ids, batch=4):
    if not gpu_ids or min(gpu_ids) < 0 or len(gpu_ids) != len(set(gpu_ids)) or batch < 1:
        raise ValueError("Specify distinct nonnegative GPU IDs and a positive batch size")
    root.mkdir(parents=True, exist_ok=True)
    meta = root / "manifest.json"
    with (root / ".lock").open("a+") as lock:
        try:
            # The earlier cn7 builder holds flock via NFS. Also check POSIX byte-range locks on cn5.
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "Index busy. Stop the previous ColEmbed builder before resuming on cn5."
            ) from exc
        if meta.exists() and read(meta)["index_id"] != plan["index_id"]:
            raise ValueError("Index directory belongs to another DocScope run")
        pending = remaining(plan, root)
        if pending:
            shards, loads = assign_documents(pending, gpu_ids)
            print(f"Remaining PDFs: {len(pending)}. Pages per GPU: {loads}")
            atomic(meta, dict(plan, complete=False))
            print("Verifying local model and page checksums once before encoding.")
            index_docscope.verify_inputs(pack, plan, Path(plan["model"]["path"]))
            os.environ["AGENT_REQUIRE_IDLE"] = "1"
            launcher.check_gpus([gpu for gpu, docs in shards.items() if docs])
            encode(plan, pack, root, shards, batch)
            missing = remaining(plan, root)
            if missing:
                raise RuntimeError(f"Missing or invalid shards for {len(missing)} PDFs. Re-run to resume.")
        atomic(meta, dict(plan, complete=True))
        load_index(root, backend="transformers")
    print(f"Index ready: {len(plan['documents'])} PDFs at {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", type=int, help="Physical GPU IDs on cn5")
    parser.add_argument("--batch", type=int, default=4, help="Pages per GPU forward pass")
    parser.add_argument("--dry-run", action="store_true", help="Read only the plan and existing shards")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not args.gpus or min(args.gpus) < 0 or len(set(args.gpus)) != len(args.gpus) or args.batch < 1:
        parser.error("Use --gpus with distinct GPU IDs, e.g. --gpus 1 5 6 7, and a positive batch size")
    plan = index_docscope.plan_for(data.PACK)
    if plan["index_id"] != read(data.OUT / "docscope_512/preparation.json")["index_id"]:
        raise ValueError("DocScope index differs from the 512-question run")
    root = data.PACK.parent / "cn7" / "index" / plan["index_id"]
    print(f"Shared index: {root}")
    if args.dry_run:
        pending = remaining(plan, root)
        _, loads = assign_documents(pending, args.gpus)
        print(f"Remaining PDFs: {len(pending)}. Pages per GPU: {loads}. Batch: {args.batch}")
        return
    build(plan, data.PACK, root, args.gpus, args.batch)


if __name__ == "__main__":
    main()
