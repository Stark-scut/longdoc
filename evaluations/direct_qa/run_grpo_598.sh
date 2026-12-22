#!/usr/bin/env bash
# Queue the verified final DocScope-598 policies for both evaluations on cn5.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4
cmd=("$PWD/../.venv_grpo/bin/python" -B -u evaluations/direct_qa/run_grpo_598.py)
for arg in "$@"; do
    case "$arg" in
        --dry-run|-h|--help) exec "${cmd[@]}" "$@" ;;
        --task*) echo 'Launch the evaluation queue without --task' >&2; exit 2 ;;
    esac
done
out=output/docscope_grpo_598/eval_296
mkdir -p "$out"
nohup "${cmd[@]}" "$@" >>"$out/launcher.log" 2>&1 </dev/null &
echo "PID=$! OUTPUT=$PWD/$out"
echo "tail -f '$PWD/$out/launcher.log'"
