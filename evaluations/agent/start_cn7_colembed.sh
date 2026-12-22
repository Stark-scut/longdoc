#!/usr/bin/env bash
# Run on cn5. The SSH terminal owns both the forward and the foreground cn7 server.
set -euo pipefail
gpu=${1:-5}
if (( $# > 1 )) || [[ ! $gpu =~ ^[0-9]+$ ]]; then
    echo "Usage: bash $0 [cn7-GPU-number]" >&2
    exit 2
fi
dst=${COLEMBED_SSH_HOST:-leizh@cn7}
remote="$(cat <<'REMOTE'
set -euo pipefail
cd /media/data5/leizh/longdoc/longdoc
py="$PWD/../.venv_grpo/bin/python"
model=/media/data5/leizh/models/nemotron-colembed-vl-4b-v2
index="$PWD/output/agent/indexes/nemotron_colembed_vl_4b_v2"
gpu=$1
[[ -x "$py" && -r "$model/config.json" && -r "$index/manifest.json" ]] || {
    echo "Check cn7 .venv_grpo, ColEmbed model and page index" >&2
    exit 1
}
"$py" -B - "$gpu" "$index" <<'PY'
import csv, json, subprocess, sys
from pathlib import Path
def query(fields):
    result = subprocess.check_output(["nvidia-smi", fields, "--format=csv,noheader,nounits"], text=True, timeout=15)
    return list(csv.reader(result.splitlines(), skipinitialspace=True))
manifest=json.loads((Path(sys.argv[2]) / 'manifest.json').read_text())
if manifest['index_id'] != '9356451612e988d515697f449f17bd93cf1a7ef97b85a88c00fc5077c0aafe68':
    sys.exit('cn7 index differs from C8192')
busy = {x[0] for x in query("--query-compute-apps=gpu_uuid") if x}
for i, uuid, name, free, util in query("--query-gpu=index,uuid,name,memory.free,utilization.gpu"):
    if i == sys.argv[1] and 'RTX 3090' in name and uuid not in busy and int(free)>=23000 and int(util)<5:
        break
else:
    sys.exit("Requested cn7 GPU is not an idle RTX 3090")
PY
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
log="output/agent/p0_cn7_gpu${gpu}_$(date +%Y%m%d_%H%M%S).log"
echo "ColEmbed GPU=$gpu on $(hostname), log=$log"
"$py" -B -u -m evaluations.agent.serve_colembed --backend nvidia \
    --model-dir "$model" --index-dir "$index" --gpu-cache-gib 2 --port 18405 2>&1 | tee "$log"
REMOTE
)"
quoted=$(python3 -c 'import shlex,sys; print(shlex.quote(sys.argv[1]))' "$remote")
exec ssh -tt -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -L 127.0.0.1:28405:127.0.0.1:18405 "$dst" "bash -c $quoted colembed $gpu"
