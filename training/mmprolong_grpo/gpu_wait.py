"""Wait for uninterrupted successful preflights before acquiring GPU locks."""

import csv
import math
import subprocess
import time
from pathlib import Path

from .pilot_store import save
from .throughput import servers


class WaitCancelled(RuntimeError):
    """A STOP_WAIT marker vetoed the launch."""


def _devices(gpus, ports):
    cards = servers.preflight(gpus, ports)
    if not isinstance(cards, dict) or set(cards) != set(gpus):
        raise ValueError("incomplete GPU query")
    ids = tuple(cards[gpu]["uuid"] for gpu in gpus)
    if len(set(ids)) != len(gpus) or any(
        not isinstance(uid, str) or not uid.startswith("GPU-") or len(uid) <= 4
        for uid in ids
    ):
        raise ValueError("missing or duplicate GPU identity")
    return ids


def wait_until_idle(
    gpus, ports, folder: Path, *, poll_s=60, idle_s=300
) -> tuple[str, ...]:
    """Require a fresh idle window each time, including after runner restarts."""
    if not (math.isfinite(poll_s) and math.isfinite(idle_s) and 0 < poll_s <= idle_s):
        raise ValueError("Expected finite 0 < poll_s <= idle_s")
    if (
        not gpus
        or len(set(gpus)) != len(gpus)
        or len(set(ports)) != len(gpus)
        or len(ports) != len(gpus)
    ):
        raise ValueError("Expected one unique port for each distinct GPU")
    folder = Path(folder)
    stops = (folder / "STOP_WAIT", folder.parent / "STOP_WAIT")

    def record(state, message, elapsed=0):
        stamp = time.strftime("%Y-%m-%d %H:%M:%S %z")
        save(
            folder / "wait.json",
            {
                "state": state,
                "message": message,
                "checked_at": stamp,
                "gpus": list(gpus),
                "ports": list(ports),
                "poll_s": poll_s,
                "idle_required_s": idle_s,
                "idle_elapsed_s": round(elapsed, 2),
            },
        )
        print(stamp, message, flush=True)

    def check_stop():
        for marker in stops:
            if marker.exists():
                message = f"GPU wait cancelled by {marker}"
                record("cancelled", message)
                raise WaitCancelled(message)

    first = last = previous = None
    while True:
        check_stop()
        started = time.monotonic()
        try:
            devices = _devices(gpus, ports)
        except (
            RuntimeError,
            OSError,
            subprocess.SubprocessError,
            csv.Error,
            TypeError,
            ValueError,
            LookupError,
        ) as exc:
            first = last = previous = None
            record(
                "waiting",
                f"Waiting for GPUs {gpus} | {type(exc).__name__} {str(exc)[:320]}",
            )
        else:
            now = time.monotonic()
            # A paused worker or a slow query must not count unobserved time.
            if now - started > poll_s:
                first = last = previous = None
                record("waiting", "Slow preflight, restarting the idle window")
            else:
                if last is None or now - last > 1.5 * poll_s or previous != devices:
                    first = now
                previous, last = devices, now
                elapsed = now - first
                check_stop()
                message = f"GPUs {gpus} idle {int(elapsed)}/{idle_s:g}s"
                if elapsed >= idle_s:
                    record(
                        "ready", message + " | rechecking under launch locks", elapsed
                    )
                    check_stop()
                    return devices
                record("idle", message, elapsed)
        deadline = time.monotonic() + poll_s
        while (remaining := deadline - time.monotonic()) > 0:
            check_stop()
            time.sleep(min(5, remaining))
