"""Measure a fixed question set, including the time to drain both replicas."""

import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack

import httpx

from ..progress import bar, estimate
from .inputs import N, request
from .metrics import Monitor
from .servers import LIMIT

LEVELS = (48, 64, 96)


def validate(reply, alias):
    if reply.get("model") != alias:
        raise ValueError("unexpected model")
    choices = reply["choices"]
    idx = [x["index"] for x in choices]
    if any(type(i) is not int for i in idx) or sorted(idx) != list(range(N)):
        raise ValueError("incomplete or repeated draws")
    if any(
        x["finish_reason"] not in {"stop", "length"}
        or not isinstance(x["message"].get("content"), str)
        for x in choices
    ):
        raise ValueError("engine error or missing response content")
    usage = reply["usage"]
    if any(
        type(usage[k]) is not int or usage[k] <= 0
        for k in ("prompt_tokens", "completion_tokens")
    ):
        raise ValueError("missing usage")
    if usage["completion_tokens"] > N * 1024 or usage["prompt_tokens"] + 1024 > 8192:
        raise ValueError("token budget mismatch")
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "output_tokens": usage["completion_tokens"],
        "length_stops": sum(x["finish_reason"] == "length" for x in choices),
    }


def _send(client, port, body):
    response = client.post(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        content=body,
        headers={"Content-Type": "application/json"},
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"HTTP {response.status_code} on {port}: {response.text[:300]}"
        )
    return response.json()


def _one(client, gpu, port, alias, item, body, start):
    t0 = time.perf_counter()
    reply = _send(client, port, body)
    end = time.perf_counter()
    stats = validate(reply, alias)
    return {
        "gpu": gpu,
        "qid": item["qid"],
        "seed": item["seed"],
        "pages": item["pages"],
        "start_s": t0 - start,
        "end_s": end - start,
        "latency_s": end - t0,
        **stats,
        "response": reply,
    }


def _stats(rows, seconds):
    durations = sorted(r["latency_s"] for r in rows)
    tokens = sum(r["output_tokens"] for r in rows)
    return {
        "wall_s": seconds,
        "questions": len(rows),
        "rollouts": len(rows) * N,
        "rollouts_min": 60 * len(rows) * N / seconds,
        "generation_tok_s": tokens / seconds,
        "output_tokens": tokens,
        "mean_output_tokens": tokens / (len(rows) * N),
        "input_tokens_per_question": sum(r["prompt_tokens"] for r in rows) / len(rows),
        "p95_question_s": durations[math.ceil(0.95 * len(rows)) - 1],
        "length_stops": sum(r["length_stops"] for r in rows),
    }


def _middle_rate(records, max_window):
    """Sum per-card rates after ramp-up and before any tested queue can drain."""
    rates = []
    for gpu in {row["gpu"] for row in records}:
        ends = sorted(row["end_s"] for row in records if row["gpu"] == gpu)
        n = len(ends)
        start, stop = n // 4, min(3 * n // 4, n - max_window)
        if not start or stop - start < 16 or ends[stop - 1] <= ends[start - 1]:
            return None
        rates.append((stop - start) * N * 60 / (ends[stop - 1] - ends[start - 1]))
    return sum(rates)


def stage(root, workload, gpus, ports, alias, level, clients, *, max_window):
    label = "warmup" if level is None else f"c{level}"
    field = "warmup" if level is None else "bench"
    workers = 2 if level is None else level // N
    jobs = []
    # Hash and serialize the local images outside the timed interval.
    # Different stage salts preserve within-stage prefix sharing.
    for shard, gpu, port, client in zip(
        workload["shards"][: len(gpus)], gpus, ports, clients, strict=True
    ):
        for item in shard[field]:
            body = request(item, alias)
            body["cache_salt"] = f"{alias}-{label}"
            jobs.append(
                (
                    client,
                    gpu,
                    port,
                    alias,
                    item,
                    json.dumps(body, separators=(",", ":")).encode(),
                )
            )
    print(f"{label}: {len(jobs)} questions x {N}, {workers} requests/GPU", flush=True)
    records = []
    completed = Counter()
    remaining = Counter(j[1] for j in jobs)
    with (
        (root / f"{label}.jsonl").open("x") as log,
        Monitor(ports, root / f"{label}_metrics.jsonl") as monitor,
    ):
        pools = {g: ThreadPoolExecutor(max_workers=workers) for g in gpus}
        try:
            start = time.perf_counter()
            tasks = {pools[j[1]].submit(_one, *j, start): j[4]["qid"] for j in jobs}
            for done in as_completed(tasks):
                try:
                    row = done.result()
                except (
                    httpx.HTTPError,
                    ValueError,
                    RuntimeError,
                    KeyError,
                    TypeError,
                ) as exc:
                    raise RuntimeError(
                        f"{label} failed on {tasks[done]}: {exc}"
                    ) from exc
                print(
                    json.dumps(row, ensure_ascii=False, allow_nan=False),
                    file=log,
                    flush=True,
                )
                row.pop("response")
                records.append(row)
                completed[row["gpu"]] += 1
                remaining[row["gpu"]] -= 1
                if len(records) % 12 == 0 or len(records) == len(jobs):
                    elapsed = time.perf_counter() - start
                    print(
                        f"{label} "
                        + bar(
                            len(records),
                            len(jobs),
                            len(records) * N * 60 / elapsed,
                            estimate(remaining, completed, elapsed),
                        ),
                        flush=True,
                    )
        finally:
            # Closing the owned servers also unblocks any outstanding requests on failure.
            for pool in pools.values():
                pool.shutdown(wait=False, cancel_futures=True)
    if len(records) != len(jobs) or len({r["qid"] for r in records}) != len(jobs):
        raise RuntimeError("incomplete or overlapping workload")
    summary = monitor.summary()
    overall = _stats(records, max(r["end_s"] for r in records))
    cards = {}
    for gpu, port in zip(gpus, ports, strict=True):
        subset = [r for r in records if r["gpu"] == gpu]
        cards[str(gpu)] = {
            **_stats(subset, max(r["end_s"] for r in subset)),
            **summary[str(port)],
        }
    print(
        f"{label} {overall['rollouts_min']:.1f} rollouts/min, {overall['generation_tok_s']:.1f} output tokens/s, {overall['wall_s']:.1f}s",
        flush=True,
    )
    return {
        "offered_sequences_per_gpu": level,
        "requests_per_gpu": workers,
        "middle_rollouts_min": _middle_rate(records, max_window),
        **overall,
        "cards": cards,
    }


def advise(stages, levels=LEVELS):
    """Prefer the lowest offer within 5% of the fastest non-preempting stage."""
    if [s["offered_sequences_per_gpu"] for s in stages] != list(levels):
        return None
    if any(
        c["preemptions"] is None
        or c["kv_peak_pct"] is None
        or c["running_peak"] is None
        or c["samples"] < 3
        for s in stages
        for c in s["cards"].values()
    ):
        return None
    stable = [
        s for s in stages if all(c["preemptions"] == 0 for c in s["cards"].values())
    ]
    if not stable:
        return None
    best = max(s["rollouts_min"] for s in stable)
    return min(
        s["offered_sequences_per_gpu"]
        for s in stable
        if s["rollouts_min"] >= 0.95 * best
    )


def _write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def benchmark(
    root, workload, gpus, ports, alias, processes, *, limit=LIMIT, levels=LEVELS
):
    stages = []
    max_window = max(levels) // N
    print(
        f"vLLM {limit} sequences/GPU, client windows {[x // N for x in levels]} questions/GPU",
        flush=True,
    )
    with ExitStack() as stack:
        clients = [
            stack.enter_context(
                httpx.Client(trust_env=False, timeout=httpx.Timeout(900, connect=10))
            )
            for _ in gpus
        ]
        for level in [None, *levels]:
            if any(p.poll() is not None for p in processes):
                raise RuntimeError("A dedicated server exited, inspect gpu*.log")
            report = stage(
                root,
                workload,
                gpus,
                ports,
                alias,
                level,
                clients,
                max_window=max_window,
            )
            if level is None:
                _write(root / "warmup.json", report)
                continue
            stages.append(report)
            _write(root / "progress.json", stages)
    selected = advise(stages, levels)
    baseline = stages[0]["rollouts_min"]
    for s in stages:
        s["speedup_vs_baseline"] = s["rollouts_min"] / baseline
        if levels[0] == 48:
            s["speedup_vs_48"] = s["speedup_vs_baseline"]
        s["estimated_8000_min"] = 8000 / s["rollouts_min"]
    result = {
        "stages": stages,
        "server_max_num_seqs": limit,
        "suggested_sequences_per_gpu": selected,
        "gpus": gpus,
        "suggested_requests_per_gpu": selected // N if selected else None,
    }
    _write(root / "summary.json", result)
    lines = [
        "# MMProLong 纯图像吞吐实测",
        "",
        f"每卡 vLLM 序列上限固定为 {limit}，每题请求 {N} 条回答。客户端提交量可以超过服务端上限。",
        "",
        "两档以上速度接近时，在未观察到抢占的档位中，选达到最快档 95% 的最低并发。缺关键指标时不自动选择。",
        "",
        f"|每卡提交序列数上限|每卡在途题数|完成回答|总秒数|回答/分钟|中段回答/分钟|输出 tokens/s|相对 {levels[0] // N} 题|截断|8000 次预计分钟|",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def display(x):
        return f"{x:.2f}" if x is not None else "—"

    for s in stages:
        lines.append(
            f"|{s['offered_sequences_per_gpu']}|{s['requests_per_gpu']}|{s['rollouts']}|{s['wall_s']:.1f}|"
            f"{s['rollouts_min']:.2f}|{display(s['middle_rollouts_min'])}|{s['generation_tok_s']:.2f}|{s['speedup_vs_baseline']:.3f}×|"
            f"{s['length_stops']}|{s['estimated_8000_min']:.1f}|"
        )
    lines += [
        "",
        "|每卡在途题数|GPU|平均运行|运行峰值|平均等待|等待峰值|零等待占比 %|KV 峰值 %|抢占|每题 P95 秒|平均输出 tokens/回答|",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in stages:
        for gpu, c in s["cards"].items():
            kv = c["kv_peak_pct"]
            lines.append(
                f"|{s['requests_per_gpu']}|{gpu}|{display(c.get('running_mean'))}|{c['running_peak']}|"
                f"{display(c.get('waiting_mean'))}|{c['waiting_peak']}|{display(c.get('waiting_zero_pct'))}|"
                f"{round(kv, 2) if kv is not None else '缺失'}|{c['preemptions']}|"
                f"{c['p95_question_s']:.2f}|{c['mean_output_tokens']:.2f}|"
            )
    lines += [
        "",
        f"按整档耗时建议每卡同时提交 {selected // N} 道题，vLLM 上限保持 {limit}。"
        if selected
        else "暂不推荐，需检查抢占或监控缺失。",
        "",
        (
            "每题 8 条，含达到长度上限的生成。时间含请求传输和两卡收尾，排除服务启动、图片打包、预热和判分。"
            "8000 次耗时按本轮合计吞吐线性外推。运行和等待峰值按约 1 秒采样。"
            "中段速度按每卡完成前四分之一后的速度相加，截止到完成四分之三或最大在途窗口开始收尾，以较早者为准。样本过少时省略。"
        ),
    ]
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return result
