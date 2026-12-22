#!/usr/bin/env bash
# Compare the two OCR sources with the same gold questions and DocLens renderer.
set -euo pipefail
cd "$(dirname "$0")/../.."
if (( $# > 1 )) || [[ $# == 1 && $1 != --dry-run ]]; then
    echo "Usage: bash $0 [--dry-run]" >&2
    exit 2
fi
out=output/mmlongbench
inputs="$out/gold_paddle18_inputs"
if [[ ! -f "$inputs/stage2_blocks_cache.jsonl" ]]; then
    "${PYTHON_BIN:-../.venv_grpo/bin/python}" evaluations/direct_qa/prepare_gold_paddle18.py
fi
launch() {
    local version="$1" gpu="$2" port="$3"
    shift 3
    local result="$out/qwen35_gold_doclens_paddle$version"
    local cmd=(bash evaluations/direct_qa/run_gold_doclens.sh --gpu-ids "$gpu"
               --ports "$port" --output-dir "$result" "$@")
    if [[ "$mode" == --dry-run ]]; then
        "${cmd[@]}" --dry-run
    else
        nohup "${cmd[@]}" >> "$result.log" 2>&1 < /dev/null &
        printf 'GPU %s | port %s | PID %s | %s.log\n' "$gpu" "$port" "$!" "$result"
    fi
}
mode="${1:-}"
launch 15 5 8065
launch 18 6 8066 --blocks "$inputs/stage2_blocks_cache.jsonl" --crop-root "$inputs/visual_crops"
