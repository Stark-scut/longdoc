#!/usr/bin/env bash
# Run the answerable-only ColEmbed + Reasoner v2 evaluation with a managed retriever.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_DIR"

export PYTHON="${PYTHON:-$REPO_DIR/../.venv_grpo/bin/python}"
export COLEMBED_BACKEND=nvidia
export COLEMBED_INDEX_DIR="${COLEMBED_INDEX_DIR:-$REPO_DIR/output/agent/indexes/nemotron_colembed_vl_4b_v2}"
retrieval_gpu="${COLEMBED_GPU_ID:-0}"
retrieval_port="${COLEMBED_PORT:-8092}"
export COLEMBED_URL="http://127.0.0.1:$retrieval_port"
export GPU_IDS="${GPU_IDS:-2}"
export CONCURRENCY="${CONCURRENCY:-24}"
export OUTPUT_DIR="${OUTPUT_DIR:-output/agent/a100_1gpu_tp1_colembed_nvidia_reasoner_v2_raw_answerable_c${CONCURRENCY}_mm3}"
agent_command=(bash "$SCRIPT_DIR/run_colembed_a100.sh" --reasoner-v2 --ports "${AGENT_PORTS:-8072}" "$@")

for arg in "$@"; do
    case "$arg" in
        -h|--help|--dry-run|--prepare-only) exec "${agent_command[@]}" ;;
    esac
done

ready_timeout="${COLEMBED_READY_TIMEOUT:-600}"
if [[ ! "$ready_timeout" =~ ^[1-9][0-9]*$ ]]; then
    echo "COLEMBED_READY_TIMEOUT must be a positive integer in seconds." >&2
    exit 2
fi
index_id="$("$PYTHON" -c 'import sys; from agent.retrieval import load_index; print(load_index(sys.argv[1], backend="transformers")["index_id"])' "$COLEMBED_INDEX_DIR")"

retrieval_pid=""
agent_pid=""
cleanup() {
    trap '' INT TERM HUP
    if [[ -n "$agent_pid" ]]; then
        kill -TERM "$agent_pid" 2>/dev/null || true
        wait "$agent_pid" 2>/dev/null || true
    fi
    if [[ -n "$retrieval_pid" ]]; then
        kill -TERM "$retrieval_pid" 2>/dev/null || true
        wait "$retrieval_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

mkdir -p "$OUTPUT_DIR/colembed"
retrieval_log="$(mktemp "$OUTPUT_DIR/colembed/server.XXXXXX.log")"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$retrieval_gpu" \
    "$PYTHON" -u -m evaluations.agent.serve_colembed --backend "$COLEMBED_BACKEND" \
    --index-dir "$COLEMBED_INDEX_DIR" --port "$retrieval_port" > "$retrieval_log" 2>&1 &
retrieval_pid=$!
echo "Waiting for ColEmbed on GPU $retrieval_gpu at $COLEMBED_URL (PID $retrieval_pid). Log: $retrieval_log"

deadline=$((SECONDS + ready_timeout))
while true; do
    if ! kill -0 "$retrieval_pid" 2>/dev/null || (( SECONDS >= deadline )); then
        echo "ColEmbed exited or did not become ready within ${ready_timeout}s. Log: $retrieval_log" >&2
        tail -n 30 "$retrieval_log" >&2
        exit 1
    fi
    # Only probe after this process has loaded the model and bound the port.
    if grep -Fq "Ready on $COLEMBED_URL;" "$retrieval_log" && \
        "$PYTHON" -c 'import sys; from agent.retrieval import check_service; check_service({"url": sys.argv[1], "index_id": sys.argv[2]})' \
        "$COLEMBED_URL" "$index_id" 2>/dev/null; then
        break
    fi
    sleep 1
done

echo "ColEmbed ready. Starting Agent on GPU $GPU_IDS with concurrency $CONCURRENCY per replica."
"${agent_command[@]}" &
agent_pid=$!
status=0
wait "$agent_pid" || status=$?
agent_pid=""
exit "$status"
