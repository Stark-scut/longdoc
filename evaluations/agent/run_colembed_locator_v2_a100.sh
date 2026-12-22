#!/usr/bin/env bash
# Run the complete Locator v2 evaluation with local or external ColEmbed.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$script_dir/../.." && pwd)"
workspace_dir="$(cd -- "$repo_dir/.." && pwd)"
cd "$repo_dir"

export PYTHON="${PYTHON:-$workspace_dir/.venv_grpo/bin/python}"
export DATA_DIR="${DATA_DIR:-$workspace_dir/data/mmlongbench}"
export OUTPUT_DIR="${OUTPUT_DIR:-output/agent/a100_3gpu_tp1_colembed_nvidia_locator_v2_budget4096_c24}"
export COLEMBED_GPU_ID="${COLEMBED_GPU_ID:-0}"
export GPU_IDS="${GPU_IDS:-3,4,5}"
export CONCURRENCY="${CONCURRENCY:-24}"
export AGENT_PORTS="${AGENT_PORTS:-8071,8072,8073}"
export VLLM_USE_V2_MODEL_RUNNER=0

command=(bash "$script_dir/run_colembed_reasoner_v2_a100.sh"
    --locator-prompt locator_v2.txt --initial-search --thinking --locator-thinking-token-budget 4096
    --locator-max-tokens 8192 --max-rounds 15
    --gpu-memory-utilization "${AGENT_GPU_MEMORY_UTILIZATION:-0.90}")
if [[ "${CONTROLLER_FINAL_REASONER:-0}" == 1 ]]; then
    command+=(--controller-final-reasoner)
fi

if (( $# > 1 )); then
    echo "Usage: $0 [--dry-run|--prepare-only]" >&2
    exit 2
fi
case "${1:-}" in
    -h|--help) echo "Usage: $0 [--dry-run|--prepare-only]"; exit 0 ;;
    ""|--dry-run|--prepare-only) ;;
    *) echo "Usage: $0 [--dry-run|--prepare-only]" >&2; exit 2 ;;
esac

"$PYTHON" -m evaluations.agent.compare_locator_v2 --samples "$DATA_DIR/samples.json"
if (( $# )); then
    exec "${command[@]}" "$1"
fi

"${command[@]}" &
evaluation_pid=$!
terminate() {
    kill -TERM "$evaluation_pid" 2>/dev/null || true
    wait "$evaluation_pid" || true
    exit 143
}
trap terminate TERM INT
wait "$evaluation_pid"
trap - TERM INT
"$PYTHON" -m evaluations.agent.compare_locator_v2 --output-dir "$OUTPUT_DIR"
