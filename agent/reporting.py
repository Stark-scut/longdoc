"""Write the official score breakdown and trace-based evidence coverage after evaluation."""

import ast
from pathlib import Path
from tempfile import TemporaryDirectory

from .evidence_coverage import analyze, markdown_report
from .logging import atomic, read
from .metrics.mmlongbench import show_results


def annotation(case, key):
    value = case.get(key) or []
    # The official renderer expects stringified Python lists and parses them in place.
    return repr(ast.literal_eval(value) if isinstance(value, str) else value)


def write_reports(root, summary, *, stage="all"):
    if stage == "agent" or not summary["run_finished"]:
        return

    root = Path(root)
    cases = read(root / "snapshot/inputs/cases.json")
    results = {row["_sample_index"]: row for row in read(root / "merged.json")}
    rows = []
    for case in cases:
        result = results[case["_sample_index"]]
        # `merged.json` also contains the Agent's stored pages. Group by frozen GT annotations.
        rows.append({"answer": case["answer"], "score": result["score"],
                     "pred": result.get("pred", "Fail to answer"),
                     "doc_type": case.get("doc_type", "Unknown"),
                     "evidence_pages": annotation(case, "evidence_pages"),
                     "evidence_sources": annotation(case, "evidence_sources")})

    with TemporaryDirectory(dir=root) as temp:
        official = Path(temp) / "merged.txt"
        show_results(rows, show_path=official)
        errors = summary["scoring_errors"]
        error_label = "scoring error" if errors == 1 else "scoring errors"
        preamble = (f"Coverage: {summary['processed']}/{summary['total']} processed; {summary['scored']} scored; "
                    f"{errors} {error_label}. Unscored samples count as zero.\n")
        official.write_text(preamble + official.read_text(encoding="utf-8"), encoding="utf-8")
        official.replace(root / official.name)

        coverage = analyze(root)
        atomic(root / "evidence_coverage.json", coverage)
        markdown = Path(temp) / "evidence_coverage.md"
        markdown.write_text(markdown_report(coverage), encoding="utf-8")
        markdown.replace(root / markdown.name)
