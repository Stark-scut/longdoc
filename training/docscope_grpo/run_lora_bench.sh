#!/usr/bin/env bash
# Start a training or diagnostic job and release all workers on exit.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
cmd=(../.venv_grpo/bin/python -B -u -m training.docscope_grpo.lora_bench)
label=lora_bench
dataset=docscope_grpo_598
for arg in "$@"; do
    if [[ "$arg" == --hybrid-v2 ]]; then dataset=docscope_grpo_962; fi
    if [[ "$arg" == --sync-test || "$arg" == --train-zero2 ]]; then
        label=lora_sync
        if [[ "$arg" == --train-zero2 ]]; then label=lora_zero2; fi
        export VIRTUAL_ENV="$(cd .. && pwd)/.venv_grpo_ds0199"
        export CUDA_HOME="${GRPO_CUDA_HOME:-/usr/local/cuda-12.4}"
        export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:$PATH"
        export TORCH_EXTENSIONS_DIR="$VIRTUAL_ENV/.torch_extensions"
        export PYTHONNOUSERSITE=1
        unset DS_ACCELERATOR DS_SKIP_CUDA_CHECK PYTHONPATH PYTHONHOME PYTHON_EXEC
        unset ACCELERATE_USE_DEEPSPEED ACCELERATE_USE_FSDP ACCELERATE_DEEPSPEED_CONFIG_FILE
        cmd[0]="$VIRTUAL_ENV/bin/python"
        [[ -x "${cmd[0]}" && -x "$CUDA_HOME/bin/nvcc" ]] || {
            echo 'Check .venv_grpo_ds0199 and GRPO_CUDA_HOME' >&2; exit 2
        }
    fi
done
if (( $# == 0 )); then exec "${cmd[@]}" --help; fi
if [[ $1 == --foreground ]]; then shift; exec "${cmd[@]}" "$@"; fi
for arg in "$@"; do
    case "$arg" in
        -h|--help|--dry-run) exec "${cmd[@]}" "$@" ;;
        --output-dir|--output-dir=*) echo 'Use the Python entry point to customize --output-dir' >&2; exit 2 ;;
    esac
done
base=output/$dataset
mkdir -p "$base"
out="$base/${label}_$(date +%Y%m%d_%H%M%S)_$$"
log="$out.log"
nohup "${cmd[@]}" --output-dir "$out" "$@" >"$log" 2>&1 </dev/null &
pid=$!
echo "PID=$pid"
echo "OUTPUT=$PWD/$out"
echo "SUMMARY=$PWD/$out/summary.json"
if [[ "$label" == lora_zero2 ]]; then
    echo "METRICS=$PWD/$out/D2/quality.jsonl"
    if [[ $dataset == docscope_grpo_962 ]]; then
        echo "ADAPTERS=$PWD/$out/D2/trainer/checkpoint-{296,458}"
    else
        echo "ADAPTERS=$PWD/$out/D2/trainer/checkpoint-{74,148,222,296}"
    fi
fi
echo "tail -f '$PWD/$log'"
