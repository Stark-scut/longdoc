"""Low-frequency, loopback-only sampling of dedicated vLLM benchmark replicas."""

import json
import math
import re
import threading
import time
from contextlib import closing
from http.client import HTTPConnection, HTTPException
from itertools import pairwise
from pathlib import Path
from statistics import fmean

_FIELDS = {
    "kv_cache_usage_perc": "kv_pct",
    "num_requests_running": "running",
    "num_requests_waiting": "waiting",
    "num_preemptions": "preemptions",
    "prefix_cache_queries": "prefix_queries",
    "prefix_cache_hits": "prefix_hits",
    "mm_cache_queries": "mm_queries",
    "mm_cache_hits": "mm_hits",
}
_LINE = re.compile(r"vllm:(\w+)(?:\{.*\})?\s+(\S+)")
_MAX_BYTES = 4 * 1024 * 1024


def _parse(text):
    """Combine engine series. KV fractions are per-engine, counters are additive."""
    data = dict.fromkeys(_FIELDS.values())
    for line in text.splitlines():
        match = _LINE.match(line)
        if not match:
            continue
        key = _FIELDS.get(match[1].removesuffix("_total"))
        if key is None:
            continue
        value = float(match[2])
        if not math.isfinite(value) or value < 0:
            continue
        if key == "kv_pct":
            if value <= 1:
                data[key] = max(data[key] or 0.0, 100 * value)
        elif value.is_integer():
            data[key] = (data[key] or 0) + int(value)
    return data


def _scrape(port):
    # Direct socket, no environment proxies or HTTP redirect following.
    with closing(HTTPConnection("127.0.0.1", port, timeout=1.0)) as conn:
        conn.request("GET", "/metrics")
        with conn.getresponse() as response:
            if response.status != 200:
                raise HTTPException(f"HTTP {response.status}")
            raw = response.read(_MAX_BYTES + 1)
            if len(raw) > _MAX_BYTES:
                raise ValueError("metrics response too large")
    return _parse(raw.decode("utf-8"))


def _summarize(rows):
    def peak(key):
        return max((r[key] for r in rows if r[key] is not None), default=None)

    def delta(key):
        # Missing boundary samples or a counter reset invalidate the delta.
        if len(rows) < 2 or rows[0][key] is None or rows[-1][key] is None:
            return None
        values = [r[key] for r in rows if r[key] is not None]
        if any(b < a for a, b in pairwise(values)):
            return None
        return values[-1] - values[0]

    def hit_pct(cache):
        queries = delta(cache + "_queries")
        hits = delta(cache + "_hits")
        return (
            100 * hits / queries
            if queries and hits is not None and hits <= queries
            else None
        )

    # Baseline and final readings bracket the counters but skew occupancy.
    def samples(key):
        return [
            r[key]
            for r in rows
            if r.get("phase") == "sample" and not r["error"] and r[key] is not None
        ]

    running = samples("running")
    waiting = samples("waiting")
    errors = sum(bool(r["error"]) for r in rows)
    return {
        "samples": len(rows) - errors,
        "errors": errors,
        "kv_peak_pct": peak("kv_pct"),
        "running_peak": peak("running"),
        "waiting_peak": peak("waiting"),
        "running_mean": fmean(running) if running else None,
        "waiting_mean": fmean(waiting) if waiting else None,
        "waiting_zero_pct": 100 * waiting.count(0) / len(waiting) if waiting else None,
        "preemptions": delta("preemptions"),
        "prefix_hit_pct": hit_pct("prefix"),
        "mm_hit_pct": hit_pct("mm"),
    }


class Monitor:
    """Take baseline/final readings synchronously and stream samples during generation."""

    def __init__(self, ports: list[int], output: Path, *, interval: float = 1.0):
        if not ports or any(type(p) is not int or not 1 <= p <= 65535 for p in ports):
            raise ValueError("invalid metrics ports")
        if (
            len(set(ports)) != len(ports)
            or not math.isfinite(interval)
            or interval <= 0
        ):
            raise ValueError("duplicate port or invalid interval")
        self.output = Path(output)
        self.interval = interval
        self._rows = {port: [] for port in ports}
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._poll, name="vllm-metrics", daemon=True
        )
        self._write_error = None

    def _sample(self, phase):
        for port, rows in self._rows.items():
            row = {
                "phase": phase,
                "port": port,
                "elapsed_s": time.monotonic() - self._start,
                "error": None,
            }
            try:
                values = _scrape(port)
                if all(v is None for v in values.values()):
                    row["error"] = "no vLLM metrics"
            except (OSError, HTTPException, ValueError) as exc:
                values = dict.fromkeys(_FIELDS.values())
                row["error"] = f"{type(exc).__name__} {exc}"
            row.update(values)
            rows.append(row)
            if self._write_error is None:
                try:
                    print(
                        json.dumps(row, allow_nan=False), file=self._stream, flush=True
                    )
                except OSError as exc:
                    self._write_error = exc

    def _poll(self):
        while not self._stop.wait(self.interval):
            self._sample("sample")

    def __enter__(self):
        self._stream = self.output.open("x", encoding="utf-8")
        self._start = time.monotonic()
        try:
            self._sample("start")
            self._thread.start()
        except BaseException:
            self._stream.close()
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        self._thread.join()
        try:
            self._sample("end")
        finally:
            self._stream.close()
        if self._write_error is not None and exc_type is None:
            raise self._write_error

    def summary(self):
        return {str(port): _summarize(rows) for port, rows in self._rows.items()}
