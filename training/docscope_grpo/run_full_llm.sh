#!/usr/bin/env bash
# One new run per invocation. External Judge and SSH tunnel are managed separately.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
py=../.venv_grpo/bin/python
cmd=("$py" -B -u -m training.docscope_grpo.full_llm)
for arg in "$@"; do
    case "$arg" in
        -h|--help|--dry-run) exec "${cmd[@]}" "$@" ;;
        --output-dir|--output-dir=*) echo 'Use the Python entry point to customize --output-dir' >&2; exit 2 ;;
    esac
done
if (( $# == 0 )); then exec "${cmd[@]}" --help; fi
run="full_llm_$(date +%Y%m%d_%H%M%S)_$$"
base=output/docscope_grpo_hybrid
mkdir -p "$base"
out="$base/$run"
log="$out.log"
nohup "${cmd[@]}" --output-dir "$out" "$@" >"$log" 2>&1 </dev/null &
pid=$!
echo "PID=$pid"
echo "OUTPUT=$PWD/$out"
echo "LAUNCHER=$PWD/$log"
echo "Follow with  tail -F '$log' '$out/rollout.log' '$out/train.log'"
