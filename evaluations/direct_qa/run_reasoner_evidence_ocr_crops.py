#!/usr/bin/env python3
"""Run e2e generation and extraction on the Agent's logged full-evidence inputs."""

import sys

from run_answerable import main


if __name__ == "__main__":
    raise SystemExit(main(["--reasoner-evidence-ocr-crops", *sys.argv[1:]]))
