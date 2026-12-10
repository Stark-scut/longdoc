#!/usr/bin/env bash
# Evaluate answerable questions using two A100 generation replicas and a ColEmbed service.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
case "${COLEMBED_BACKEND:-vllm}" in
    vllm) index_suffix="_vllm" run_name="colembed" ;;
    nvidia) index_suffix="" run_name="colembed_nvidia" ;;
    *) echo "COLEMBED_BACKEND must be vllm or nvidia" >&2; exit 2 ;;
esac
export GPU_IDS="${GPU_IDS:-0,1}"
export OUTPUT_DIR="${OUTPUT_DIR:-output/agent/a100_2gpu_tp1_${run_name}_answerable_c${CONCURRENCY:-4}_mm3}"

exec bash "$SCRIPT_DIR/run_a100.sh" \
    --answerable-only \
    --colembed-url "${COLEMBED_URL:-http://127.0.0.1:8091}" \
    --colembed-index-dir "${COLEMBED_INDEX_DIR:-$REPO_DIR/output/agent/indexes/nemotron_colembed_vl_4b_v2${index_suffix}}" \
    "$@"
