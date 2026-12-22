#!/usr/bin/env bash
# Launch Full and its local judge in the background, preserving the source run.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
base=output/docscope_grpo_hybrid
src="$base/pair_20261215_231108"
extra=()
if [[ ${1:-} == --resume ]]; then
    src=${2:?Pass the previous Full-only output directory after --resume}
    extra+=(--resume)
    shift 2
fi
run="full_$(date +%Y%m%d_%H%M%S)_$$"
out="$base/$run"
full_root=/media/data4/leizh/docscope_grpo_hybrid
cmd=(../.venv_grpo/bin/python -B -u -m training.docscope_grpo.hybrid_pair
     --full-only-from "$src" --full-root "$full_root" --output-dir "$out"
     --generation-batch-size 16 --preflight "${extra[@]}" "$@")
if [[ " $* " == *" --dry-run "* ]]; then
    exec "${cmd[@]}"
fi
timeout 20s nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
mkdir "$out"
nohup "${cmd[@]}" >"$out/launcher.log" 2>&1 </dev/null &
echo "PID=$!"
echo "OUTPUT=$PWD/$out"
echo "FULL=$full_root/$run/train_b16/full"
echo "Follow with   tail -f '$out/launcher.log'"
