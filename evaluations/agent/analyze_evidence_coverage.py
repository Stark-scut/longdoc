"""Audit answerable questions in a schema 3 Agent run using its frozen inputs and traces."""

import argparse
import json
from pathlib import Path

from agent.evidence_coverage import analyze, markdown_row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--markdown-row", action="store_true", help="Print a single row for the experiment log")
    args = parser.parse_args()
    try:
        report = analyze(args.run_dir.resolve())
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    print(markdown_row(report) if args.markdown_row else json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
