#!/usr/bin/env bash
# Run one variant. Launch a, b and c separately to keep logs and process IDs independent.
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${1:-}" in
    a|v4a) variant=v4a; gpu=0 ;;
    b|v4b) variant=v4b; gpu=1 ;;
    c|v4c) variant=v4c; gpu=2 ;;
    *) echo "Usage: $0 {a|b|c} [--no-document-scheduling] [--dry-run | --compare-only]" >&2; exit 2 ;;
esac
shift
base=output/mmlongbench/qwen35_gold_ocr_crops
out="${base}_agent_reasoner_${variant}_extract_v3"
port=$(("${BASE_PORT:-8051}" + gpu))
echo "Reasoner $variant + Extract v3 | GPU $gpu | port $port | $out"
exec "${PYTHON_BIN:-$PWD/../.venv_grpo/bin/python}" -u evaluations/direct_qa/run_gold_agent_reasoner.py \
    --baseline-dir "$base" \
    --reference-reasoner-dir "${base}_agent_reasoner_v3_reextract_v3" \
    --reasoner-prompt "agent/prompts/reasoner_${variant}.txt" \
    --candidate-prompt agent/prompts/extract_v3.txt \
    --output-dir "$out" --gpu-ids "$gpu" --ports "$port" \
    --concurrency "${CONCURRENCY:-48}" "$@"
