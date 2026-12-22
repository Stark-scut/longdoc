"""Sample physical GPUs from the launcher, once per job, outside Swift ranks."""
import json
import statistics
import subprocess
import time

from agent.logging import atomic, stamp


def gpu_sample(ids=None):
    command = ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
               "--format=csv,noheader,nounits"]
    if ids:
        command.append("--id=" + ",".join(map(str, ids)))
    raw = subprocess.check_output(command, text=True, timeout=10)
    return {int(i): [int(m), int(u)] for i, m, u in
            (line.split(",") for line in raw.splitlines())}


def wait_with_monitor(child, folder, ids, interval=5):
    """Return the original training exit code even if telemetry is unavailable."""
    start = time.monotonic()
    path = folder / "resources.jsonl"
    samples, errors = [], 0
    print("GPU samples:", path, flush=True)
    try:
        with path.open("x") as stream:
            while child.poll() is None:
                before = time.monotonic()
                try:
                    readings = gpu_sample(ids)
                    record = {"gpu": {i: readings[i] for i in ids}}
                except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                    record = {"sampling_error": str(exc)}
                # A slow query can outlive the job. Don't attribute a new job's
                # GPU activity to this one.
                if child.poll() is not None:
                    break
                if "gpu" in record:
                    samples.append(record["gpu"])
                else:
                    errors += 1
                    if errors == 1 or errors % 60 == 0:
                        print("GPU sampling failed:", record["sampling_error"], flush=True)
                now = time.monotonic()
                record.update(timestamp=stamp(), seconds=round(now - start, 3),
                              query_s=round(now - before, 3))
                print(json.dumps(record), file=stream, flush=True)
                try:
                    child.wait(timeout=max(1, interval - (now - before)))
                except subprocess.TimeoutExpired:
                    pass
        per_gpu = {}
        for i in ids:
            util = [sample[i][1] for sample in samples]
            per_gpu[i] = dict(
                avg_gpu_util_pct=round(statistics.mean(util), 2) if util else None,
                sampled_peak_mib=max((sample[i][0] for sample in samples), default=None),
            )
        report = dict(
            exit_code=child.returncode, interval_s=interval, samples=len(samples),
            sampling_errors=errors, wall_s=round(time.monotonic() - start, 2),
            avg_gpu_util_pct=round(statistics.mean(sample[i][1] for sample in samples
                                                   for i in ids), 2) if samples else None,
            per_gpu=per_gpu,
        )
        atomic(folder / "resources_summary.json", report)
        print("GPU summary:", report, flush=True)
    except OSError as exc:
        print("Cannot write GPU telemetry:", exc, flush=True)
    return child.wait()
