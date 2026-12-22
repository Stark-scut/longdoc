"""Audit the frozen Locator-128 run and assemble a separate, report-only retry view."""

import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.evaluation import aggregate, result_path
from agent.logging import atomic, read, sha
from agent.tools import INITIAL_SEARCH_SOURCE
from evaluations.agent.compare_locator_v2 import verify_cohort

EXPECTED = {"initial": 93, "dynamic": 51}
CASES = "snapshot/inputs/cases.json"
ASSETS = "snapshot/inputs/assets.json"


def _technical(code, error=None):
    # Like context_limit, exhausting the frozen 128-image budget is a policy outcome.
    if code == "http_400" and "At most 128 image(s) may be provided in one prompt." in (error or {}).get(
        "message", ""
    ):
        return False
    return code.startswith("http_") or code in {
        "retrieval_error",
        "timeout",
        "network_error",
        "wall_budget",
        "input_asset_changed",
        "input_or_agent_error",
        "image_unavailable",
        "invalid_response_json",
        "invalid_response",
        "unexpected_finish",
    }


def _trace(root, row):
    """Inspect controller and model observations. A recovered HTTP retry is invisible to the Agent."""
    index = row["_sample_index"]
    trace = Path(row["agent_trace"])
    local = result_path(root, index).parent / trace.name
    if local.resolve() != trace.resolve():
        raise ValueError(f"Wrong Agent trace for sample {index}: {trace}")
    stop = row["stop_reason"]
    issue = stop if _technical(stop, row.get("error")) else None
    if row["scoring_status"] == "error":
        issue = "scoring_error"
    timeouts = []
    initial = ends = scores = 0
    counts = Counter()
    with local.open(encoding="utf-8") as stream:
        for seq, line in enumerate(stream, 1):
            event = json.loads(line)
            kind = event["event"]
            if event["sequence"] != seq or (seq == 1) != (kind == "sample_start"):
                raise ValueError(f"Broken event sequence in {trace}:{seq}")
            if kind == "sample_start":
                if any(event[k] != row[k] for k in ("sample_index", "doc_id", "question")):
                    raise ValueError(f"Wrong sample in {trace}")
            elif kind == "session_end":
                ends += 1
                if event["result"]["stop_reason"] != stop or any(
                    row[k] != value for k, value in event["result"].items()
                ):
                    raise ValueError(f"Session result differs from merged row in {trace}")
            elif kind == "offline_score" and row["latest_trace"] == str(trace):
                scores += 1
                if event["score"] != row["score"] or event["pred"] != row["pred"]:
                    raise ValueError(f"Score differs from merged row in {trace}")
            elif kind == "tool_result":
                name, outcome = event["name"], event["outcome"]
                first = name == "search" and event["source"] == INITIAL_SEARCH_SOURCE
                initial += first
                code = "" if outcome["ok"] else outcome["error"]["code"]
                # The controller logs skipped calls too, without executing them.
                if code not in {"dependency_failed", "session_terminated"}:
                    counts[name] += 1
                if first and code:
                    issue = f"initial_search:{code}"
                elif _technical(code, outcome.get("error")):
                    issue = f"{name}:{code}"
                if (
                    name == "search"
                    and code == "retrieval_error"
                    and outcome["error"]["message"] == "timed out"
                ):
                    timeouts.append("initial" if first else "dynamic")
    # A worker can fail before the Agent produces a session_end. Never accept that row.
    if stop not in {"input_asset_changed", "input_or_agent_error"} and (
        initial != 1
        or ends != 1
        or counts != row["tool_counts"]
        or (row["scoring_status"] == "scored" and row["latest_trace"] == str(trace) and scores != 1)
    ):
        raise ValueError(f"Incomplete Agent trace in {trace}")
    return timeouts, issue


def _load(root):
    run = read(root / "run_config.json")
    summary = read(root / "summary.json")
    cases = read(root / CASES)
    merged = read(root / "merged.json")
    if (
        not cases
        or not summary["run_finished"]
        or not (summary["processed"] == run["total"] == len(cases) == len(merged))
    ):
        raise ValueError(f"Incomplete evaluation in {root}")
    rows, issues, timeouts = {}, {}, {}
    for case, row in zip(cases, merged):
        i = case["_sample_index"]
        # The Agent result overwrites evidence_pages with its own memory. The
        # frozen gold page labels live in the cases snapshot, not in merged.json.
        if (
            i in rows
            or row["sample_index"] != i
            or row["input_fingerprint"] != run["fingerprint"]
            or any(row[k] != v for k, v in case.items() if k != "evidence_pages")
            or row["execution_status"] not in {"completed", "incomplete", "error"}
            or row["scoring_status"] not in {"scored", "not_answered", "error"}
        ):
            raise ValueError(f"Mismatched, duplicate or unfinished sample {i} in {root}")
        rows[i] = row
        errors, issue = _trace(root, row)
        if errors:
            timeouts[i] = errors
        if issue:
            issues[i] = issue
    return run, cases, rows, issues, timeouts


def _original(root):
    run, cases, rows, _, timeouts = _load(root)
    verify_cohort(cases)
    counts = Counter(kind for errors in timeouts.values() for kind in errors)
    if counts != EXPECTED or len(timeouts) != sum(EXPECTED.values()):
        raise ValueError(
            f"Expected disjoint search timeouts {EXPECTED}, got {counts} on {len(timeouts)} questions"
        )
    return run, cases, rows, {i: errors[0] for i, errors in timeouts.items()}


def select(original: Path) -> dict[int, str]:
    """Return the fixed question IDs affected by ColEmbed timeouts, including hidden first searches."""
    return _original(original)[3]


def problems(root: Path) -> dict[int, str]:
    """Find infrastructure failures in a finished retry batch, independently of its scores."""
    return _load(root)[3]


def _identity(run):
    cfg = run["config"]
    return (
        cfg["colembed"]["index_id"],
        cfg["roles"]["locator"]["checkpoint_identity"],
        cfg["roles"]["reasoner"]["checkpoint_identity"],
        cfg["roles"]["extractor"]["model"],
    )


def combine(original: Path, attempts: list[Path], dest: Path) -> None:
    """Use the first technically valid attempt for each affected ID, even if the score drops."""
    original, dest = original.resolve(), dest.resolve()
    attempts = [path.resolve() for path in attempts]
    sources = [original, *attempts]
    if any(root == dest or root in dest.parents for root in sources):
        raise ValueError("The retry report must be separate from all source runs")
    run, cases, rows, selected = _original(original)
    frozen = {case["_sample_index"]: case for case in cases}
    pending = set(selected)
    replacements, batches = {}, []
    for path in attempts:
        retry, subset, results, issues, _ = _load(path)
        if (
            _identity(run) != _identity(retry)
            or results.keys() != pending
            or any(case != frozen[case["_sample_index"]] for case in subset)
        ):
            raise ValueError(f"Model, index or outstanding question set differs at {path}")
        batches.append({"path": str(path), "total": len(results), "problems": issues})
        for i, row in results.items():
            if i in issues:
                continue
            replacements[i] = {
                "kind": selected[i],
                "batch": len(batches),
                "source_fingerprint": row["input_fingerprint"],
                "old_trace": rows[i]["agent_trace"],
                "new_trace": row["agent_trace"],
                "old_score": rows[i]["score"],
                "new_score": row["score"],
                "old_stop": rows[i]["stop_reason"],
                "new_stop": row["stop_reason"],
            }
            # Evidence coverage checks one cohort fingerprint. Keep the source
            # run's fingerprint and original absolute trace path in the manifest.
            rows[i] = {**row, "input_fingerprint": run["fingerprint"]}
        pending = set(issues)
    if pending:
        raise ValueError(f"Still have {len(pending)} unresolved technical failures")

    hashes = {str(root): sha(root / "merged.json") for root in sources}
    if dest.exists():
        if (dest / "repair.json").is_file():
            saved = read(dest / "repair.json")
            if (
                saved["sources"] == hashes
                and saved["merged_sha"] == sha(dest / "merged.json")
                and saved["after"] == read(dest / "summary.json")
            ):
                return
        raise ValueError(f"Refusing to overwrite an existing report: {dest}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp)
        (stage / CASES).parent.mkdir(parents=True)
        for name in (CASES, ASSETS):
            shutil.copyfile(original / name, stage / name)
        atomic(
            stage / "run_config.json",
            {
                "schema": 3,
                "implementation": "locator-retry-report",
                "total": len(rows),
                "fingerprint": run["fingerprint"],
                "config": run["config"],
            },
        )
        for i, row in rows.items():
            result = result_path(stage, i)
            result.parent.mkdir(parents=True)
            result.write_text(json.dumps(row, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            for key in ("agent_trace", "latest_trace"):
                trace = Path(row[key])
                if key == "agent_trace" or row[key] != row["agent_trace"]:
                    (result.parent / trace.name).symlink_to(trace.resolve(strict=True))
        after = aggregate(stage, persist=True)
        if read(stage / "merged.json") != list(rows.values()):
            raise ValueError("Aggregation changed a selected source row")
        atomic(
            stage / "repair.json",
            {
                "sources": hashes,
                "merged_sha": sha(stage / "merged.json"),
                "before": read(original / "summary.json"),
                "after": after,
                "preserved": len(rows) - len(replacements),
                "replaced": len(replacements),
                "batches": batches,
                "replacements": replacements,
            },
        )
        stage.rename(dest)
