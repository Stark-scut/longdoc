"""Continuous, bounded Agent dispatch with no rollout-group synchronization."""

import json
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from agent.logging import atomic, stamp

from . import verify, worker


def capacity(limit, elapsed):
    return min(limit, 12 if elapsed < 60 else 24 if elapsed < 120 else limit)


def pending(rows, rollouts, done):
    # Adjacent questions reuse a PDF's vectors. Start large groups early but
    # pull from one shared queue so a busy replica never strands pending work.
    docs = defaultdict(list)
    for r in rows:
        for j in range(rollouts):
            key = r["index"], j
            if key not in done:
                docs[r["doc_id"]].append(key)
    return deque(key for group in sorted(docs.values(), key=len, reverse=True) for key in group)


def report(args, rows, start, done, previous, active, errors, metrics):
    elapsed = time.monotonic() - start
    rate = 3600 * (len(done) - previous) / max(elapsed, 0.001)
    groups = Counter(i for i, _ in done)
    total = len(rows) * args.rollouts
    costs = Counter()
    gpu_done = Counter()
    for r in done.values():
        costs["search"] += r["search_seconds"]
        for name, usage in r["agent_cost"]["by_role"].items():
            costs[name] += usage["seconds"]
        gpu_done[r["gpu"]] += 1
    info = {
        "updated_at": stamp(),
        "total": total,
        "saved": len(done),
        "pending": total - len(done),
        "questions_complete": sum(n == args.rollouts for n in groups.values()),
        "questions": len(rows),
        "trajectories_per_hour": round(rate, 2),
        "eta_minutes": round(60 * (total - len(done)) / rate, 1) if rate else None,
        "active": {gpu: active[gpu] for gpu in args.gpus},
        "saved_by_gpu": dict(gpu_done),
        "per_gpu_limit": capacity(args.concurrency, elapsed),
        "cumulative_seconds": dict(costs),
        "stop_reasons": dict(Counter(r["stop_reason"] for r in done.values())),
        "technical_attempts_this_run": dict(errors),
        "retrieval": metrics,
    }
    atomic(args.output / "progress.json", info)
    with (args.output / "progress.jsonl").open("a") as f:
        print(json.dumps(info), file=f)
    print(
        f"{info['updated_at']}  {len(done)}/{total}  full groups {info['questions_complete']}/{len(rows)}  "
        f"{rate:.1f}/h  ETA {info['eta_minutes']} min  active {info['active']}  "
        f"search queue {metrics.get('queue_depth', '-')} P95 (s) {metrics.get('p95_seconds', '-')}  "
        f"technical attempts {sum(errors.values())}",
        flush=True,
    )


def dispatch(args, rows, docs, index_id, hits, done, *, check, metrics):
    queue = pending(rows, args.rollouts, done)
    previous = len(done)
    active, attempts, errors = Counter(), Counter(), Counter()
    cfg = {
        g: worker.config(args.port + n, args.port + len(args.gpus), index_id) for n, g in enumerate(args.gpus)
    }
    started = time.monotonic()
    next_report = started
    running = {}
    failures = 0
    pool = ThreadPoolExecutor(max_workers=len(cfg) * args.concurrency, thread_name_prefix="agent")
    try:
        while queue or running:
            check()
            now = time.monotonic()
            limit = capacity(args.concurrency, now - started)
            for gpu, config in cfg.items():
                while queue and active[gpu] < limit:
                    i, j = queue.popleft()
                    r = rows[i]
                    f = pool.submit(worker.run, args.output, r, j, docs[r["doc_id"]], config)
                    running[f] = (gpu, i, j)
                    active[gpu] += 1
                    attempts[i, j] += 1
            if now >= next_report:
                report(args, rows, started, done, previous, active, errors, metrics())
                next_report = now + 20
            finished, _ = wait(running, timeout=1, return_when=FIRST_COMPLETED)
            for f in finished:
                gpu, i, j = running.pop(f)
                active[gpu] -= 1
                result = f.result()
                row = rows[i]
                record = verify.save(args.output, row, j, result, gpu, hits[row["qid"]])
                if record:
                    done[i, j] = record
                    failures = 0
                    continue
                code = result["technical_error"]
                errors[code] += 1
                failures += 1
                print(
                    f"Technical failure {i}-{j} on GPU {gpu} ({code}), trace {result['trace']}",
                    flush=True,
                )
                if attempts[i, j] <= args.retries:
                    queue.append((i, j))
                if failures >= 16:
                    raise RuntimeError("16 consecutive infrastructure failures. Inspect logs before resuming.")
        report(args, rows, started, done, previous, active, errors, metrics())
    finally:
        # On interruption let the owner close the servers immediately. Running
        # client threads can leave orphan traces but never publish a result.
        pool.shutdown(wait=False, cancel_futures=True)
