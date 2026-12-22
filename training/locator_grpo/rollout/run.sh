#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
export TOKENIZERS_PARALLELISM=false NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NCCL_IB_DISABLE=1 NCCL_NET=Socket VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_V2_MODEL_RUNNER=0 AGENT_REQUIRE_IDLE=1
unset PYTHONHOME
py="$PWD/../.venv_grpo/bin/python"
module=training.locator_grpo.rollout
case "${1:-}" in
    --cpu-test) exec "$py" -B -m unittest discover -s training/locator_grpo/rollout -v ;;
    --score) shift; exec "$py" -B -u -m "$module.score" "$@" ;;
    "") set -- --help ;;
esac
exec "$py" -B -u -m "$module.launch" "$@"
