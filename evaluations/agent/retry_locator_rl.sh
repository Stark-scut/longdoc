#!/usr/bin/env bash
# cn5. Only the local service processes receive visible GPUs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD"
export TOKENIZERS_PARALLELISM=false NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NCCL_IB_DISABLE=1 NCCL_NET=Socket VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_V2_MODEL_RUNNER=0
export DOCSCOPE_JUDGE_MODEL=p2-extract-v3 AGENT_REQUIRE_IDLE=1 AGENT_GPU_WAIT_SECONDS=0
export COLEMBED_RECONNECT_SECONDS=0
exec "$PWD/../.venv_grpo/bin/python" -B -u -m evaluations.agent.retry_locator_rl "$@"
