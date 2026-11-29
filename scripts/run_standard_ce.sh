#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "Usage: bash scripts/run_standard_ce.sh PYTHON DATA_ROOT RESNET_WEIGHTS MAMBA_WEIGHTS" >&2
    exit 2
fi

python_bin=$1
data_root=$2
export PYTHONPATH=src
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p artifacts/logs
exec 9>artifacts/logs/standard-ce.lock
flock -n 9 || { echo "Standard CE runner is already active" >&2; exit 1; }
exec >>artifacts/logs/standard-ce.log 2>&1
trap 'status=$?; printf "[%s] Standard CE runner exited with status %s\n" "$(date -Iseconds)" "$status"' EXIT

run_one() {
    local config=$1 run_id=$2 weights=$3
    local output="artifacts/runs/$run_id"
    local resume=()
    if [[ -f "$output/completed.json" ]]; then
        printf '[%s] %s already complete\n' "$(date -Iseconds)" "$run_id"
        return
    fi
    if [[ -f "$output/last.pt" ]]; then
        resume=(--resume)
    fi
    printf '[%s] Starting %s\n' "$(date -Iseconds)" "$run_id"
    "$python_bin" -m capsulevision.cli train --config "$config" --weights "$weights" \
        --data-root "$data_root" "${resume[@]}"
}

run_one configs/resnet_ce.yaml E1_resnet_ce_s2026 "$3"
run_one configs/mamba_ce.yaml E2_mamba_ce_s2026 "$4"
