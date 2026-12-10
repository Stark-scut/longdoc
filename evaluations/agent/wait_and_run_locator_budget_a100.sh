#!/usr/bin/env bash
# Wait for GPUs 1 and 2, then run the two Locator thinking-budget evaluations.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/../.."

interval="${POLL_INTERVAL_SECONDS:-60}"
if [[ ! "$interval" =~ ^[1-9][0-9]*$ ]]; then
    echo "POLL_INTERVAL_SECONDS must be a positive integer." >&2
    exit 2
fi
command -v nvidia-smi >/dev/null
mkdir -p output/agent
exec 9>output/agent/.wait_and_run_locator_budget_a100.lock
if ! flock -n 9; then
    echo "A Locator budget watcher is already running in this checkout." >&2
    exit 1
fi

log() { printf '[%s] %s\n' "$(date '+%F %T %Z')" "$*"; }

gpus_idle() {
    local devices apps
    if ! devices="$(nvidia-smi --query-gpu=index,uuid,memory.free,memory.total,utilization.gpu --format=csv,noheader,nounits)" ||
        ! apps="$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)"; then
        echo "Could not query GPU state."
        return 1
    fi

    awk -F, -v apps="$apps" '
        BEGIN {
            n = split(apps, lines, "\n")
            for (i = 1; i <= n; i++) {
                gsub(/[[:space:]]/, "", lines[i])
                if (lines[i] == "" || lines[i] == "Norunningprocessesfound") continue
                if (split(lines[i], app, ",") != 2 || app[1] !~ /^(GPU|MIG)-/ || app[2] !~ /^[0-9]+$/) {
                    print "Could not parse GPU compute processes."
                    invalid = 1
                } else {
                    processes[app[1]]++
                }
            }
        }
        {
            gsub(/[[:space:]]/, "")
            if ($1 != "1" && $1 != "2") next
            seen[$1]++
            if (NF != 5 || $2 !~ /^GPU-/ || $3 !~ /^[0-9]+$/ || $4 !~ /^[0-9]+$/ ||
                $4 <= 0 || $5 !~ /^[0-9]+$/) {
                printf "GPU %s state is unavailable.\n", $1
                invalid = 1
                next
            }
            compute = processes[$2] + 0
            idle = $3 * 100 >= $4 * 85 && $5 <= 10 && compute == 0
            printf "GPU %s free=%s/%s MiB utilization=%s%% compute_processes=%d %s\n", \
                   $1, $3, $4, $5, compute, idle ? "idle" : "busy"
            if (!idle) busy = 1
        }
        END {
            if (seen[1] != 1 || seen[2] != 1) {
                print "Expected GPU 1 and GPU 2 in the GPU inventory."
                invalid = 1
            }
            exit (invalid || busy)
        }
    ' <<< "$devices"
}

child_pid=""
cleanup() {
    if [[ -n "$child_pid" ]]; then
        kill -TERM "$child_pid" 2>/dev/null || true
        wait "$child_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'exit 129' HUP

log "Polling GPU 1 and GPU 2 every ${interval}s."
status=0
for budget in 2048 4096; do
    while true; do
        if state="$(gpus_idle)"; then
            log "$state"
            break
        fi
        log "$state"
        sleep "$interval" 9>&- &
        child_pid=$!
        wait "$child_pid"
        child_pid=""
    done

    output_dir="output/agent/a100_2gpu_tp1_colembed_nvidia_initial_search10_locator_budget${budget}_reasoner_v2_raw_answerable_c32_mm3"
    log "Starting Locator budget ${budget}. Log: ${output_dir}.log"
    VLLM_USE_V2_MODEL_RUNNER=0 COLEMBED_GPU_ID=0 GPU_IDS=1,2 AGENT_PORTS=8071,8072 CONCURRENCY=32 \
      OUTPUT_DIR="$output_dir" bash "$script_dir/run_colembed_reasoner_v2_a100.sh" \
      --initial-search --locator-thinking-token-budget "$budget" >> "${output_dir}.log" 2>&1 9>&- &
    child_pid=$!
    run_status=0
    wait "$child_pid" || run_status=$?
    child_pid=""
    log "Locator budget ${budget} exited with status ${run_status}."
    if (( run_status != 0 )); then
        status=1
    fi
done
exit "$status"
