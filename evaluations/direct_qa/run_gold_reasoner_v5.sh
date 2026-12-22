#!/usr/bin/env bash
# One vLLM replica per variant, all questions eligible for concurrent processing.
set -euo pipefail
cd "$(dirname "$0")/../.."
base=output/mmlongbench/qwen35_gold_ocr_crops
concurrency=${CONCURRENCY:-48}
max_seqs=${MAX_NUM_SEQS:-$concurrency}
case "${1:-}" in
    a|v5a) variant=v5a; gpu=0 ;;
    b|v5b) variant=v5b; gpu=1 ;;
    c|v5c) variant=v5c; gpu=2 ;;
    *) echo "Usage: $0 {a|b|c} [--dry-run | --compare-only]" >&2; exit 2 ;;
esac
shift
port=$((${BASE_PORT:-8051} + gpu))
out="${base}_agent_reasoner_${variant}_extract_v3"
echo "Reasoner $variant + Extract v3 | GPU $gpu | port $port | $out"
exec "${PYTHON_BIN:-$PWD/../.venv_grpo/bin/python}" -u evaluations/direct_qa/run_gold_agent_reasoner.py \
    --baseline-dir "$base" \
    --reference-reasoner-dir "${base}_agent_reasoner_v4a_extract_v3" \
    --reasoner-prompt "agent/prompts/reasoner_${variant}.txt" \
    --candidate-prompt agent/prompts/extract_v3.txt \
    --output-dir "$out" --gpu-ids "$gpu" --ports "$port" \
    --no-document-scheduling --concurrency "$concurrency" --max-num-seqs "$max_seqs" "$@"
