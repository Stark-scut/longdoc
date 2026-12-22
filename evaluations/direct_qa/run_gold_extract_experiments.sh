#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python_bin="${PYTHON_BIN:-$PWD/../.venv_grpo/bin/python}"
base=output/mmlongbench/qwen35_gold_ocr_crops
src=${base}_agent_reasoner_v3
case "${1:-}" in
  1|2)
    gpu=$(($1-1))
    version=$(($1+1))
    out=${src}_reextract_v${version}
    args=(--source-dir "$src" --prompt "agent/prompts/extract_v${version}.txt")
    ;;
  3)
    gpu=2
    out=${base}_protocol_extract_v1
    args=(--convert-e2e --source-dir "$base" --prompt agent/prompts/e2e_to_reasoner.txt)
    ;;
  *) echo "Usage: $0 {1|2|3} [--dry-run]" >&2; exit 2 ;;
esac
shift
exec "$python_bin" -u evaluations/direct_qa/reextract_gold_agent_reasoner.py \
  "${args[@]}" --output-dir "$out" --gpu-ids "$gpu" --ports "$((8051+gpu))" \
  --concurrency "${CONCURRENCY:-48}" "$@"
