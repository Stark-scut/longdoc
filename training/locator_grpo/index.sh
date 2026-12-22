#!/usr/bin/env bash
# Build DocScope's shared Transformers index on cn5. The children each see one physical GPU.
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
unset PYTHONPATH PYTHONHOME
exec ../.venv_grpo_ds0199/bin/python -B -u -m training.locator_grpo.index "$@"
