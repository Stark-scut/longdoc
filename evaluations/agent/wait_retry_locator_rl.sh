#!/usr/bin/env bash
# The existing nohup supervisor owns both the wait and the one-shot retry.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mode=--nohup
if [[ ${1:-} == --dry-run ]]; then
    mode=--dry-run
    shift
fi
exec bash retry_locator_rl.sh "$mode" --wait-for-idle "$@"
