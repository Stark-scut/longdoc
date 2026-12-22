#!/usr/bin/env bash
# cn5. A single supervisor owns the lock until both evaluations finish.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost"
export AGENT_REQUIRE_IDLE=1 AGENT_GPU_WAIT_SECONDS=3600
export NCCL_IB_DISABLE=1 NCCL_NET=Socket VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_V2_MODEL_RUNNER=0
py="$PWD/../.venv_grpo/bin/python"
cmd=("$py" -B -u -m training.docscope_grpo.pair_962)
base="$PWD/output/docscope_grpo_962"
case "${1:-}" in
    --dry-run) exec "${cmd[@]}" --dry-run ;;
    --check-services) exec "$py" -B -u evaluations/direct_qa/run_grpo_962.py --check-services ;;
    --resume-eval) [[ $# == 2 && -f "$2/started" ]] || { echo 'Expected --resume-eval <existing pair directory>' >&2; exit 2; } ;;
    '') ;;
    *) echo 'Usage: bash training/docscope_grpo/run_962_pair.sh [--dry-run | --check-services | --resume-eval RUN]'; exit 2 ;;
esac
exec 9>>"$base/paired.lock"
flock -n 9 || { echo "A paired run is already active. See $base/latest_pair" >&2; exit 1; }
if (( $# == 0 )); then
    "${cmd[@]}" --preflight
    root="$base/pair_$(date +%Y%m%d_%H%M%S)_$$"
    mkdir "$root"
    action=--start
else
    root=$(realpath "$2")
    [[ $(dirname "$root") == "$base" && $(basename "$root") == pair_* ]] || exit 2
    action=--resume-eval
fi
ln -sfnT "$root" "$base/latest_pair"
nohup "${cmd[@]}" "$action" "$root" >>"$root/launcher.log" 2>&1 </dev/null &
pid=$!
echo "$pid" > "$root/supervisor.pid"
echo "PID=$pid"
echo "RUN=$root"
echo "tail -F '$root/launcher.log' '$root/lora.log' '$root/full.log'"
echo "SUMMARY=$root/summary.md"
