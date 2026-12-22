#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
base=output/mmlongbench/qwen35_gold_ocr_crops
data=../aaai_commit/data/mmlongbench
exec "${PYTHON_BIN:-../.venv_grpo/bin/python}" -u evaluations/direct_qa/run_replicas.py \
  --input "$base/answerable_samples.json" --images-dir "$data/images_1024" \
  --blocks "$data/stage2_blocks_cache.jsonl" --crop-root "$data/visual_crops" \
  --evidence-ocr-crops --doclens-input --no-truncate-long-documents \
  --output-dir output/mmlongbench/qwen35_gold_doclens \
  --model-path /media/data5/leizh/models/Qwen3.5-9B --gpu-ids 0,1 --ports 8047,8048 \
  --shard-strategy document --document-scheduling --document-warmup --document-window 4 \
  --warmup-concurrency 2 --extraction-concurrency 2 --concurrency 32 \
  --document-token-budget 350000 --page-content-cache-mb 512 \
  --max-num-seqs 32 --max-num-batched-tokens 4096 --mm-processor-cache-gb 4 \
  --enable-prefix-caching --enforce-eager --gpu-memory-utilization 0.95 \
  --max-model-len 262144 --max-pixels 1048576 --max-tokens 8192 --extract-max-tokens 2048 \
  --temperature 0 --extract-temperature 0 --no-enable-thinking --seed 0 "$@"
