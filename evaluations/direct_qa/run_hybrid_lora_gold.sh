#!/usr/bin/env bash
# The same GPU serves the merged Reasoner first and the unmodified extractor next.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
gpu="${GPU_ID:-7}"
out=output/mmlongbench/docscope_grpo_hybrid_lora94_v5c_extract_v3
adapter=output/docscope_grpo_hybrid/pair_20261215_231108/train_b16/lora/checkpoint-94
cmd=(../.venv_grpo/bin/python -B -u evaluations/direct_qa/run_grpo_gold_pair.py
     --lora-only "$adapter" --lora-gpus "$gpu" --output-dir "$out"
     --port-base "${PORT_BASE:-18670}" --concurrency "${CONCURRENCY:-48}")
if [[ ${1:-} == --dry-run ]]; then
    exec "${cmd[@]}" --dry-run
fi
if (( $# )); then echo "Usage: bash $0 [--dry-run]" >&2; exit 2; fi
timeout 20s nvidia-smi -i "$gpu" --query-gpu=index,name,memory.free,utilization.gpu --format=csv
mkdir -p "$out"
nohup "${cmd[@]}" >>"$out/launcher.log" 2>&1 </dev/null &
echo "PID=$! OUTPUT=$PWD/$out"
echo "tail -f '$out/launcher.log'"
