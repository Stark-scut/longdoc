#!/usr/bin/env bash
# Run on cn5 in separate foreground terminals. Only the remote workers see GPUs.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec ../.venv_grpo_ds0199/bin/python -B -u -m training.locator_grpo.cn7 "$@"
