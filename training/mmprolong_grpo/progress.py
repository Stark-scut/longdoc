"""Text progress and file-only monitoring of prior and current pilot runs."""

import fcntl
import json
import math
import shutil
import sys
import time
from collections import Counter


def estimate(remaining, completed, elapsed):
    """Independent GPU queues drain in parallel. Only use rates from this attempt."""
    if not sum(remaining.values()):
        return 0
    if elapsed <= 0 or sum(completed.values()) < 5:
        return None
    estimates = []
    for gpu, left in remaining.items():
        if not left:
            continue
        if not completed.get(gpu):
            return None
        estimates.append(left * elapsed / completed[gpu])
    return math.ceil(max(estimates))


def duration(seconds):
    if seconds is None:
        return "--:--:--"
    minutes, sec = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{sec:02d}"


def bar(done, total, rate=None, eta=None):
    width = 20
    filled = done * width // total
    result = (
        f"[{'#' * filled}{'-' * (width - filled)}] {done / total:6.1%} {done}/{total}"
    )
    if rate is not None:
        result += f" | {rate:.1f} rollouts/min | ETA {duration(eta)}"
    return result


def _read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def _active(root):
    with (root / ".lock").open() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def snapshot(root):
    """Return the latest line, extra status detail and whether to refresh."""
    result = _read(root / "DONE")
    if result:
        n = result["questions"]
        return (
            f"{bar(n, n)} DONE | {result['rollouts']} rollouts",
            str(root / "rollouts.jsonl"),
            False,
        )
    info = _read(root / "latest.json")
    if not info:
        return "No run yet", str(root), False
    folder = root / info["folder"]
    run = _read(folder / "run.json")
    progress = _read(folder / "progress.json")
    total = progress.get("total", run.get("total", info.get("total", 1000)))
    gpus = list(map(str, run.get("gpus", info.get("gpus", [6, 7]))))
    log = folder / "runner.log"
    details = f"PID {info['pid']} | {log}"
    if (folder / "CANCELLED").exists():
        return "CANCELLED before GPU launch", details, False
    active = _active(root)
    if (
        info.get("wait_for_idle")
        and not progress
        and active
        and not (folder / "FAILED").exists()
    ):
        pending = _read(folder / "pending.json")
        if not pending:
            return "Checking inputs and checkpoints", details, True
        line = bar(total - pending["pending"], total)
        probe = _read(folder / "wait.json")
        if (folder / "LAUNCHING").exists():
            message = "starting vLLM"
        elif (folder / "STOP_WAIT").exists():
            message = "cancelling wait"
        else:
            message = (
                probe.get("checked_at", "") + " " + probe.get("message", "waiting")
            )
        return line + " | " + message, details, True
    if active and "remaining_by_gpu" in progress and not (folder / "FAILED").exists():
        # Large runs publish a consistent snapshot instead of listing every file.
        counts = {
            g: len(range(j, total, len(gpus))) - progress["remaining_by_gpu"][g]
            for j, g in enumerate(gpus)
        }
        done = progress["completed"]
    else:
        counts = Counter(
            gpus[int(p.stem) % len(gpus)]
            for p in (root / "questions").glob("*.json")
            if p.stem.isdigit()
        )
        done = counts.total()
    if (folder / "FAILED").exists():
        return (
            bar(done, total) + " FAILED",
            details + "\n" + (folder / "FAILED").read_text()[-1200:],
            False,
        )
    if not active:
        if (root / "DONE").exists():
            return snapshot(root)
        return bar(done, total) + " stopped. Run start to resume.", details, False
    if done == total:
        return bar(done, total) + " finalizing", details, True
    if not progress:
        return bar(done, total) + " starting", details, True
    remaining = {
        g: len(range(j, total, len(gpus))) - counts[g] for j, g in enumerate(gpus)
    }
    eta = estimate(remaining, progress["new_by_gpu"], progress["seconds"])
    line = bar(done, total, progress["rollouts_min"], eta)
    age = time.time() - (folder / "progress.json").stat().st_mtime
    if age > 90:
        line = bar(done, total) + f" | last update {duration(age)} ago"
    else:
        line += " | " + " ".join(f"GPU{g} {counts[g]}" for g in gpus)
    return line, details, True


def status(root, watch=False):
    terminal = sys.stdout.isatty() and watch
    try:
        while True:
            line, details, active = snapshot(root)
            refresh = watch and active
            if terminal and refresh:
                # Six device counters can wrap and break carriage-return updates.
                width = max(1, shutil.get_terminal_size().columns - 1)
                if len(line) > width:
                    if "rollouts/min" in line:
                        line = line.split(" | GPU", 1)[0]
                    elif " | " in line:
                        line = line.split(" | ", 1)[1]
                    line = line[:width]
            print(
                ("\r\033[K" if terminal else "") + line,
                end="" if terminal and refresh else "\n",
                flush=True,
            )
            if not refresh:
                print(details)
                return
            time.sleep(3)
    except KeyboardInterrupt:
        print()
