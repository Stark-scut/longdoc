#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
gpu="${GPU_ID:-7}"
out=output/mmlongbench/docscope_grpo_hybrid_full94_v5c_extract_v3
cmd=(../.venv_grpo/bin/python -B -u evaluations/direct_qa/run_hybrid_full_gold.py
     --gpu "$gpu" --output-dir "$out" --port-base "${PORT_BASE:-18680}" --concurrency "${CONCURRENCY:-48}")
if [[ ${1:-} == --dry-run ]]; then
    exec "${cmd[@]}" --dry-run
fi
if (( $# )); then echo "Usage: bash $0 [--dry-run]" >&2; exit 2; fi
timeout 20s nvidia-smi -i "$gpu" --query-gpu=index,name,memory.free,utilization.gpu --format=csv
mkdir -p "$out"
nohup "${cmd[@]}" >>"$out/launcher.log" 2>&1 </dev/null &
echo "PID=$! OUTPUT=$PWD/$out"
echo "tail -f '$out/launcher.log'"
