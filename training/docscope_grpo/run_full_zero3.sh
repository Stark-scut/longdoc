#!/usr/bin/env bash
# Full-LLM launcher. Default to five steps.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export VIRTUAL_ENV="$(cd .. && pwd)/.venv_grpo_ds0199"
export CUDA_HOME="${GRPO_CUDA_HOME:-/usr/local/cuda-12.4}"
export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:$PATH"
export TORCH_EXTENSIONS_DIR="$VIRTUAL_ENV/.torch_extensions/zero3_cpuadam"
export MAX_JOBS="${MAX_JOBS:-2}"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
# Only the torchrun subprocess receives the four selected device IDs.
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2
unset DS_ACCELERATOR DS_SKIP_CUDA_CHECK PYTHONPATH PYTHONHOME PYTHON_EXEC
unset ACCELERATE_USE_DEEPSPEED ACCELERATE_USE_FSDP ACCELERATE_DEEPSPEED_CONFIG_FILE
cmd=("$VIRTUAL_ENV/bin/python" -B -u -m training.docscope_grpo.full_zero3)
if (( $# == 0 )); then exec "${cmd[@]}" --help; fi
if [[ $1 == --foreground ]]; then shift; exec "${cmd[@]}" "$@"; fi
label=smoke
steps=5
dataset=docscope_grpo_598
for arg in "$@"; do
    case "$arg" in
        --full-run) label=296; steps=296 ;;
        --hybrid-v2) dataset=docscope_grpo_962 ;;
        -h|--help|--dry-run) exec "${cmd[@]}" "$@" ;;
        --output-dir|--output-dir=*) echo 'Use the Python module to set --output-dir' >&2; exit 2 ;;
    esac
done
if [[ $dataset == docscope_grpo_962 && $steps == 296 ]]; then label=458; steps=458; fi
run="full_llm_zero3_${label}_$(date +%Y%m%d_%H%M%S)_$$"
base=output/$dataset
mkdir -p "$base"
out="$base/$run"
nohup "${cmd[@]}" --output-dir "$out" "$@" >"$out.log" 2>&1 </dev/null &
echo "PID=$!"
echo "OUTPUT=$PWD/$out"
echo "SUMMARY=$PWD/$out/summary.json"
echo "CHECKPOINT=/media/data4/leizh/$dataset/$run/checkpoint-$steps"
echo "tail -F '$PWD/$out.log'"
