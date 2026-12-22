"""One-shot P3 admission check. Invoked by train p3 --wait before starting torchrun."""
from datetime import datetime
import fcntl
import shutil
import subprocess
import time

import psutil


def log(message):
    print(f"[{datetime.now():%F %T}] {message}", flush=True)


def query(fields):
    return subprocess.check_output(
        ["nvidia-smi", fields, "--format=csv,noheader,nounits"],
        text=True, stderr=subprocess.STDOUT, timeout=12).splitlines()


def blocked(ids, destination):
    cards = {}
    for line in query("--query-gpu=index,uuid,memory.free,utilization.gpu"):
        index, uuid, free, utilization = (x.strip() for x in line.split(","))
        if int(index) in ids:
            if not uuid.startswith("GPU-"):
                raise ValueError(f"Unknown GPU UUID: {uuid}")
            cards[int(index)] = (uuid, int(free), int(utilization))
    busy = {s.strip() for s in query("--query-compute-apps=gpu_uuid") if s.strip()}
    if any(not uuid.startswith("GPU-") for uuid in busy):
        raise ValueError("Cannot identify GPU compute processes")
    reasons = []
    for gpu in ids:
        if gpu not in cards:
            reasons.append(f"GPU {gpu} missing")
            continue
        uuid, free, util = cards[gpu]
        if uuid in busy or free <= 47000 or util >= 5:
            reasons.append(f"GPU {gpu} free={free} MiB util={util}% compute={uuid in busy}")
    # Match the existing four-card Full launcher, including CPU offload headroom.
    if psutil.virtual_memory().available < 210 * 2**30:
        reasons.append("available host RAM below 210 GiB")
    if shutil.disk_usage(destination).free < 76 * 2**30:
        reasons.append("free checkpoint space below 76 GiB")
    return ", ".join(reasons)


def lock(path):
    handle = path.open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise
    return handle


def wait_and_lock(ids, root, destination):
    """Hold only the watcher lock while waiting. Return live locks to the trainer."""
    ids = sorted(ids)
    try:
        watcher = lock(root / ("p3_wait_" + "_".join(map(str, ids)) + ".lock"))
    except BlockingIOError:
        raise SystemExit(f"P3 already waiting or running on {ids}")
    log(f"Watching GPUs {ids} every 15 s. Need 3 consecutive idle checks.")
    stable = 0
    while True:
        handles = []
        try:
            reason = blocked(ids, destination)
            stable = 0 if reason else stable + 1
            log(f"Waiting: {reason}" if reason else f"All idle {stable}/3")
            if stable == 3:
                for gpu in ids:
                    handles.append(lock(root / f"gpu{gpu}.lock"))
                reason = blocked(ids, destination)
                if not reason:
                    log(f"Starting P3 once on {ids}")
                    return [watcher, *handles]
                stable = 0
                log(f"Final check failed: {reason}")
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            stable = 0
            log(f"Check or pilot lock failed, retrying: {exc}")
        for handle in handles:
            handle.close()
        time.sleep(15)
