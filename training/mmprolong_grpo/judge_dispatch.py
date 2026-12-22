"""Submit unique v3 keys to two dedicated, loopback-only Judge replicas."""

import json
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from functools import partial

import httpx

from .pilot_inputs import FOLDER
from .pilot_store import save
from .progress import bar, duration, estimate
from .reward_v3.judge import Judge, JudgePending
from .throughput import servers
from .throughput.metrics import Monitor


def _post(client, port, body):
    try:
        reply = client.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body)
        if reply.status_code in (400, 401, 403, 404, 422):
            raise RuntimeError(
                f"Judge HTTP {reply.status_code} on port {port}. Inspect the dedicated server log."
            )
        reply.raise_for_status()
    except httpx.HTTPError as exc:
        # The native v3 retry handler catches OSError.
        raise OSError(f"Local Judge request failed on port {port}") from exc
    result = reply.json()
    if result["model"] != body["model"]:
        raise RuntimeError(f"Unexpected Judge alias on port {port}")
    if len(result["choices"]) != 1 or result["choices"][0]["finish_reason"] != "stop":
        raise ValueError("Incomplete Judge verdict")
    return result["choices"][0]["message"]["content"]


def _lookup(judge, key, task):
    judge.clear_events()
    try:
        judge._run(*task)
    finally:
        if len(judge.events) != 1 or judge.events[0]["key"] != key:
            raise RuntimeError("Judge key drift during scoring")
    return judge.events[0]


def uncached(tasks, offline):
    """Read and validate existing native entries. Never send traffic on this path."""
    if offline.transport is not None:
        raise ValueError("Expected an offline Judge")
    todo = []
    for key, task in tasks.items():
        try:
            _lookup(offline, key, task)
        except JudgePending as exc:
            if str(exc) != "cache_miss":
                raise RuntimeError(f"Invalid cache entry for {key}: {exc}") from exc
            if not offline._fits(offline._body(task[0], task[1], True)):
                raise ValueError(f"Judge input exceeds the context limit for {key}")
            todo.append(key)
    # Sort by cache hash to disperse multi-item tasks across replicas.
    return sorted(todo)


def _one(config, transport, key, task):
    # Judge.events is mutable. Each request owns its own Judge instance.
    judge = Judge(**config, transport=transport)
    try:
        return _lookup(judge, key, task)
    except JudgePending:
        return judge.events[0]


def _dispatch(stack, folder, config, tasks, todo, gpus, ports, limit, procs):
    lanes = {}
    for gpu, port in zip(gpus, ports, strict=True):
        client = stack.enter_context(
            httpx.Client(
                trust_env=False,
                timeout=httpx.Timeout(300, connect=10),
                limits=httpx.Limits(
                    max_connections=limit, max_keepalive_connections=limit
                ),
            )
        )
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=limit))
        lanes[gpu] = (pool, partial(_post, client, port))
    total = len(tasks)
    resumed = total - len(todo)
    remaining = Counter(gpus[i % 2] for i in range(len(todo)))
    completed = Counter()
    failed = []
    retries = 0
    start = time.monotonic()
    last = start
    with (folder / "events.jsonl").open("x") as events:
        # Validate both endpoints with real tasks. The first 50 are part of the batch.
        for keys in (todo[:50], todo[50:]):
            queues = {gpu: iter(keys[j::2]) for j, gpu in enumerate(gpus)}
            futures = {}

            def submit(gpu, queues=queues, futures=futures):
                key = next(queues[gpu], None)
                if key is not None:
                    pool, transport = lanes[gpu]
                    job = pool.submit(_one, config, transport, key, tasks[key])
                    futures[job] = (key, gpu)

            for gpu in gpus:
                for _ in range(limit):
                    submit(gpu)
            while futures:
                ready, _ = wait(futures, timeout=3, return_when=FIRST_COMPLETED)
                if any(p.poll() is not None for p in procs):
                    raise RuntimeError("Dedicated Judge stopped. See gpu*.log.")
                for job in ready:
                    key, gpu = futures.pop(job)
                    result = job.result()
                    print(json.dumps({"gpu": gpu, **result}), file=events, flush=True)
                    retries += result["retries"]
                    if result["error"]:
                        failed.append(key)
                    completed[gpu] += 1
                    remaining[gpu] -= 1
                    submit(gpu)
                    n = completed.total()
                    now = time.monotonic()
                    if n == 1 or n % 50 == 0 or n == len(todo) or now - last >= 5:
                        last = now
                        elapsed = now - start
                        eta = estimate(remaining, completed, elapsed)
                        speed = n / elapsed
                        save(
                            folder / "progress.json",
                            {
                                "total": total,
                                "resumed": resumed,
                                "attempted": n,
                                "resolved": resumed + n - len(failed),
                                "by_gpu": dict(completed),
                                "failed": len(failed),
                                "retries": retries,
                                "seconds": elapsed,
                                "eta_s": eta,
                                "requests_s": speed,
                            },
                        )
                        print(
                            bar(resumed + n, total)
                            + f" | {speed:.1f} requests/s | ETA {duration(eta)} | failed {len(failed)}",
                            flush=True,
                        )
            if failed:
                save(folder / "pending.json", failed)
                raise RuntimeError(
                    f"{len(failed)} unresolved verdicts. Resume with the same start command."
                )
    return dict(completed)


def run_replicas(folder, config, tasks, todo, gpus, ports, limit):
    # Release only the child process groups created by replicas. Stop servers
    # before waiting on HTTP clients if the run is interrupted.
    with (
        ExitStack() as stack,
        servers.replicas(
            folder,
            gpus,
            ports,
            config["model"],
            limit=limit,
            lock_dir=FOLDER.parent,
            judge=True,
        ) as procs,
        Monitor(ports, folder / "metrics.jsonl") as monitor,
    ):
        counts = _dispatch(
            stack, folder, config, tasks, todo, gpus, ports, limit, procs
        )
    save(folder / "metrics_summary.json", monitor.summary())
    return counts
