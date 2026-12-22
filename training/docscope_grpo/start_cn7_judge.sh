#!/usr/bin/env bash
# Run on cn5 in tmux. SSH owns the port forward and the remote foreground terminal.
set -euo pipefail
profile=judge
local_port=28765
remote_port=18765
if [[ ${1:-} == --extract ]]; then
    shift
    profile=extract
    local_port=28785
    remote_port=18785
fi
gpu=${1:-auto}
if (( $# > 1 )) || [[ ! "$gpu" =~ ^(auto|[0-9]+)$ ]]; then
    echo "Usage: bash $0 [--extract] [cn7-GPU-number|auto]" >&2
    exit 2
fi
dst=${JUDGE_SSH_HOST:-leizh@cn7}
seqs=${JUDGE_MAX_NUM_SEQS:-8}
batch_tokens=${JUDGE_MAX_BATCHED_TOKENS:-4096}
if [[ ! $seqs =~ ^[1-9][0-9]*$ || ! $batch_tokens =~ ^[1-9][0-9]*$ ]] || (( batch_tokens < seqs )); then
    echo "Use positive integers with JUDGE_MAX_BATCHED_TOKENS >= JUDGE_MAX_NUM_SEQS" >&2
    exit 2
fi
remote="$(cat <<'REMOTE'
set -euo pipefail
cd /media/data5/leizh/longdoc
py="$PWD/.venv_grpo/bin/python"
model=/media/data5/leizh/models/Qwen3.5-9B
profile=$2
port=$3
seqs=$4
batch_tokens=$5
name=docscope-judge
length=4096
seed=42
template=(--chat-template-content-format string)
if [[ $profile == extract ]]; then
    name=p2-extract-v3
    length=16384
    seed=0
    template=(--chat-template-content-format openai --reasoning-parser qwen3)
fi
[[ -x "$py" && -r "$model/config.json" ]] || { echo "Check cn7 venv and model paths" >&2; exit 1; }
gpu=$("$py" -B - "$1" "$port" <<'PY'
import csv, socket, subprocess, sys
from importlib.metadata import version
def query(fields):
    result = subprocess.check_output(["nvidia-smi", fields, "--format=csv,noheader,nounits"], text=True, timeout=15)
    return list(csv.reader(result.splitlines(), skipinitialspace=True))
with socket.socket() as sock:
    sock.bind(("127.0.0.1",int(sys.argv[2])))
print("cn7 vLLM",version("vllm"), file=sys.stderr)
busy = {x[0] for x in query("--query-compute-apps=gpu_uuid") if x}
cards = query("--query-gpu=index,uuid,name,memory.free,utilization.gpu")
for i, uuid, name, free, util in cards:
    if sys.argv[1] in ("auto",i) and "RTX 3090" in name and uuid not in busy and int(free)>=23000 and int(util)<5:
        print(i)
        break
else:
    sys.exit("No matching idle RTX 3090. Check cn7 GPU usage.")
PY
)
export CUDA_VISIBLE_DEVICES="$gpu" CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
log="$PWD/docscope_${profile}_gpu${gpu}_$(date +%Y%m%d_%H%M%S).log"
echo "$name GPU=$gpu on $(hostname), max_num_seqs=$seqs max_num_batched_tokens=$batch_tokens log=$log"
"$py" -B -u -m vllm.entrypoints.openai.api_server \
    --model "$model" --served-model-name "$name" \
    --host 127.0.0.1 --port "$port" --dtype bfloat16 --tensor-parallel-size 1 \
    --max-model-len "$length" --max-num-seqs "$seqs" --max-num-batched-tokens "$batch_tokens" \
    --gpu-memory-utilization 0.90 --limit-mm-per-prompt '{"image":0,"video":0}' \
    --enforce-eager --seed "$seed" --enable-chunked-prefill --enable-prefix-caching \
    --mamba-cache-mode align "${template[@]}" \
    --default-chat-template-kwargs '{"enable_thinking":false}' 2>&1 | tee "$log"
REMOTE
)"
# Quote for the login shell, preserving the here-document and JSON on cn7.
quoted=$(python3 -c 'import shlex,sys; print(shlex.quote(sys.argv[1]))' "$remote")
exec ssh -tt -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -L "127.0.0.1:$local_port:127.0.0.1:$remote_port" "$dst" "bash -c $quoted service $gpu $profile $remote_port $seqs $batch_tokens"
