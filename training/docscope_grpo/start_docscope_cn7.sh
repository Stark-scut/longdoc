#!/usr/bin/env bash
# From cn5 in tmux. Transfer only page PNGs, the index plan and inference code.
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu=${1:-auto}
batch=${2:-4}
[[ $# -le 2 && $gpu =~ ^(auto|[0-9]+)$ && $batch =~ ^[1-9][0-9]*$ ]] || { echo "Usage: $0 [cn7-gpu|auto] [batch]"; exit 2; }
dst=${COLEMBED_SSH_HOST:-leizh@cn7}
out=output/docscope_grpo_598
remote=/media/data5/leizh/longdoc/longdoc/output/docscope_grpo_598/cn7
../.venv_grpo/bin/python -B -c 'from training.docscope_grpo.index_docscope import plan_for; from pathlib import Path; print(plan_for(Path("output/docscope_grpo_598/pages"))["index_id"])'
ctrl=$(mktemp -d)
cleanup() {
  ssh -S "$ctrl/socket" -O exit "$dst" </dev/null 2>/dev/null || true
  rmdir "$ctrl" 2>/dev/null || true
}
trap cleanup EXIT
ssh -M -S "$ctrl/socket" -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes \
    -L 127.0.0.1:28406:127.0.0.1:18406 -fN "$dst"
ssh -S "$ctrl/socket" "$dst" "mkdir -p '$remote/code' '$remote/pages' && df -h '$remote'"
rsync -aLR --partial -e "ssh -S $ctrl/socket" \
    agent/{__init__,client,documents,logging,retrieval}.py \
    evaluations/agent/{colembed_reference,encode_colembed_pages,serve_colembed}.py \
    training/docscope_grpo/index_docscope.py "$dst:$remote/code/"
rsync -aL --partial --info=progress2 -e "ssh -S $ctrl/socket" "$out/pages/" "$dst:$remote/pages/"
ssh -tt -S "$ctrl/socket" "$dst" "set -eo pipefail
  cd '$remote/code'
  export OMP_NUM_THREADS=4
  /media/data5/leizh/longdoc/.venv_grpo/bin/python -B -u -m training.docscope_grpo.index_docscope \
    --root '$remote' --gpu '$gpu' --batch '$batch' --port 18406 2>&1 | tee -a '$remote/index_service.log'"
