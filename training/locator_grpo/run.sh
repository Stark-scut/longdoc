#!/usr/bin/env bash
# Foreground by design. Ctrl-C closes the workers owned by this launcher.
set -euo pipefail
cd "$(dirname "$0")/../.."
export VIRTUAL_ENV="$(cd .. && pwd)/.venv_grpo_ds0199"
export CUDA_HOME="${GRPO_CUDA_HOME:-/usr/local/cuda-12.4}"
export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:$PATH"
export TORCH_EXTENSIONS_DIR="$VIRTUAL_ENV/.torch_extensions"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export IMAGE_MIN_TOKEN_NUM=4 IMAGE_MAX_TOKEN_NUM=1024 OMP_NUM_THREADS=4
unset DS_ACCELERATOR DS_SKIP_CUDA_CHECK PYTHONPATH PYTHONHOME PYTHON_EXEC
unset ACCELERATE_USE_DEEPSPEED ACCELERATE_USE_FSDP ACCELERATE_DEEPSPEED_CONFIG_FILE
module=training.locator_grpo.launch
if [[ "${1:-}" == "--prepare-512" ]]; then
    module=training.locator_grpo.prepare
    shift
fi
if (( $# == 0 )); then set -- --help; fi
for arg in "$@"; do
    case "$arg" in
        --cpu-test|--dry-run|--verify|--check|--check=*|-h|--help)
            export CUDA_VISIBLE_DEVICES='' DS_ACCELERATOR=cpu
            if [[ "$arg" == --cpu-test ]]; then
                exec "$VIRTUAL_ENV/bin/python" -B -m unittest discover -s training/locator_grpo/tests -v
            fi
            break ;;
    esac
done
exec "$VIRTUAL_ENV/bin/python" -B -u -m "$module" "$@"
