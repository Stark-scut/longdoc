"""Verify the 859-question cohort and compare Locator v2 to the offline reference."""

import argparse
from pathlib import Path

from agent.documents import select_cases
from agent.logging import fingerprint, read
from .replay_locator_budgets import stats


QUESTION_COUNT = 859
COHORT_FINGERPRINT = "b91db2b408950b8f9e180e7f8baec107600213581ea2e44927d037b6fd6b30ea"
# Original cohort points after replacing the 48 failure rows and correcting sample 73.
REFERENCE_ACC = 476.11003611032385 / QUESTION_COUNT


def verify_cohort(cases):
    if len(cases) != QUESTION_COUNT or fingerprint(cases) != COHORT_FINGERPRINT:
        raise ValueError("The selected questions differ from the original 859-question cohort. Check DATA_DIR.")


def write_comparison(output):
    cases = read(output / "snapshot/inputs/cases.json")
    verify_cohort(cases)
    summary = read(output / "summary.json")
    if not summary["run_finished"] or summary["processed"] != QUESTION_COUNT:
        raise ValueError("Run must finish all 859 questions before comparison.")
    acc = summary["accuracy"]
    current = stats(output, [case["_sample_index"] for case in cases])
    if current is None:
        raise ValueError("Cannot compare before merged.json is available.")
    lines = [
        "# Locator v2 vs. the offline reference",
        "",
        "The reference replaces the original scores of 48 failures with their 4096-budget "
        "replay scores and corrects the empty-list scoring of sample 73. "
        "Locator v2 reruns all 859 questions.",
        "",
        "| Metric | Offline reference | Locator v2 |",
        "| --- | ---: | ---: |",
        f"| Official ACC | {REFERENCE_ACC:.2%} | {acc:.2%} |",
        f"| ACC change | — | {(acc - REFERENCE_ACC) * 100:+.2f} pp |",
    ]
    lines.extend(f"| {name} | — | {current[name]} |" for name in (
        "Official F1", "Scored", "Official full score", "Locator truncations", "Locator timeouts",
        "Round limit reached", "Reached Reasoner", "Pending",
    ))
    lines.append(f"| Scoring errors | — | {summary['scoring_errors']} |")
    if fallback := summary.get("controller_final_reasoner"):
        lines.extend(f"| Final-round controller Reasoner {label} | — | {fallback[key]} |"
                     for key, label in (("attempted", "calls"), ("answered", "answers"),
                                        ("scored", "scored"), ("full_score", "full score")))
    report = output / "comparison.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Locator v2 ACC {acc:.2%} vs. {REFERENCE_ACC:.2%}; comparison saved to {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--samples", type=Path, help="Validate the answerable cohort before starting")
    mode.add_argument("--output-dir", type=Path, help="Compare a finished run with the offline reference")
    args = parser.parse_args()
    try:
        if args.samples:
            verify_cohort(select_cases(args.samples, answerable_only=True))
            print(f"Validated the original {QUESTION_COUNT}-question cohort.", flush=True)
        else:
            write_comparison(args.output_dir)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
