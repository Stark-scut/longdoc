#!/usr/bin/env bash
# Run three Qwen3.5 sampling configurations on the same GT evidence questions.
set -euo pipefail

dry_run="${1:-}"
if (( $# > 1 )) || [[ -n "$dry_run" && "$dry_run" != "--dry-run" ]]; then
    printf 'Usage: %s [--dry-run]\n' "$0" >&2
    exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$script_dir/../.." && pwd)"
cd -- "$repo_dir"

python_bin="${PYTHON_BIN:-$repo_dir/../.venv_grpo/bin/python}"
runner=("$python_bin" -u "$script_dir/run_gold_evidence_ocr_crops.py")
output_root="output/mmlongbench"
common=(
    --agent-dir output/agent/a100_4gpu_tp1_status_c4_mm3
    --concurrency 64 --no-document-scheduling
    --max-tokens 8192 --min-p 0.0 --repetition-penalty 1.0
)

if ! command -v "$python_bin" >/dev/null; then
    printf 'Cannot find Python: %s\n' "$python_bin" >&2
    exit 1
fi
if [[ "$dry_run" != "--dry-run" ]]; then
    mkdir -p -- "$output_root"
fi

launch() {
    local name="$1"
    local gpu="$2"
    local port="$3"
    shift 3
    local output_dir="$output_root/qwen35_gold_ocr_crops_best_$name"
    local command=("${runner[@]}" "${common[@]}" --gpu-ids "$gpu" --ports "$port" --output-dir "$output_dir" "$@")

    if [[ "$dry_run" == "--dry-run" ]]; then
        "${command[@]}" --dry-run
    else
        nohup "${command[@]}" >> "$output_dir.log" 2>&1 < /dev/null &
        printf '%s | GPU %s | port %s | PID %s | log %s\n' "$name" "$gpu" "$port" "$!" "$output_dir.log"
    fi
}

launch thinking 2 8052 \
    --enable-thinking --thinking-token-budget 6144 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5

launch nonthinking_reasoning 3 8053 \
    --no-enable-thinking --temperature 1.0 --top-p 1.0 --top-k 40 --presence-penalty 2.0

launch nonthinking_general 5 8055 \
    --no-enable-thinking --temperature 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.5
