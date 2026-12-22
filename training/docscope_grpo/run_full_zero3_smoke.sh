#!/usr/bin/env bash
set -euo pipefail
for arg in "$@"; do
    if [[ "$arg" == --full* ]]; then
        echo "Use run_full_zero3.sh for a full run" >&2
        exit 2
    fi
done
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_full_zero3.sh" "$@"
