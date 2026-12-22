#!/usr/bin/env bash
# Complete MMLongBench-Doc Agent with a dedicated local retrieval GPU.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
workspace="$(cd .. && pwd)"
export GPU_IDS="${GPU_IDS:-4}" COLEMBED_GPU_ID="${COLEMBED_GPU_ID:-3}"
if [[ ! "$GPU_IDS" =~ ^[0-9]+$ || ! "$COLEMBED_GPU_ID" =~ ^[0-9]+$ || "$GPU_IDS" == "$COLEMBED_GPU_ID" ]]; then
    echo "Use separate single GPU indices for GPU_IDS and COLEMBED_GPU_ID." >&2
    exit 2
fi
unset COLEMBED_URL
export PYTHON="${PYTHON:-$workspace/.venv_grpo/bin/python}"
export DATA_DIR="${DATA_DIR:-$workspace/aaai_commit/data/mmlongbench}"
export MODEL_PATH="${MODEL_PATH:-$workspace/../models/Qwen3.5-9B}"
export COLEMBED_MODEL_DIR="${COLEMBED_MODEL_DIR:-$workspace/../models/nemotron-colembed-vl-4b-v2}"
export COLEMBED_PORT="${COLEMBED_PORT:-18093}" AGENT_PORTS="${AGENT_PORTS:-18074}"
export CONCURRENCY="${CONCURRENCY:-24}"
export CONTROLLER_FINAL_REASONER=1 REASONER_PROTOCOL=v5c
export OUTPUT_DIR="${OUTPUT_DIR:-output/agent/cn5_col${COLEMBED_GPU_ID}_agent${GPU_IDS}_locator_v2_reasoner_v5c_extract_v3_c${CONCURRENCY}}"
echo "ColEmbed GPU $COLEMBED_GPU_ID port $COLEMBED_PORT | Qwen GPU $GPU_IDS port $AGENT_PORTS | Locator v2 / Reasoner v5c / Extract v3 | concurrency $CONCURRENCY | $OUTPUT_DIR"
exec bash evaluations/agent/run_colembed_locator_v2_a100.sh "$@"
