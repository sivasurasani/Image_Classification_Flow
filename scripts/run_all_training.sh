#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "Usage: bash scripts/run_all_training.sh PYTHON DATA_ROOT RESNET_WEIGHTS MAMBA_WEIGHTS" >&2
    exit 2
fi

python_bin=$1
data_root=$2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p artifacts/logs
exec 8>artifacts/logs/all-training.lock
flock -n 8 || { echo "All-training runner is already active" >&2; exit 1; }
exec >>artifacts/logs/all-training.log 2>&1
trap 'status=$?; printf "[%s] Training queue exited with status %s\n" "$(date -Iseconds)" "$status"' EXIT
printf '[%s] Waiting for the standard-CE runner to release the GPU\n' "$(date -Iseconds)"
exec 9>artifacts/logs/standard-ce.lock
flock 9

run_one() {
    local config=$1 run_id=$2 weights=$3 source=src
    local output="artifacts/runs/$run_id"
    local resume=()
    if [[ -f "$output/completed.json" ]]; then
        printf '[%s] %s already complete\n' "$(date -Iseconds)" "$run_id"
        return
    fi
    if [[ -f "$output/last.pt" ]]; then
        resume=(--resume)
        source=$("$python_bin" - "$output/metadata.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

metadata = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for candidate in (Path("src"), Path("artifacts/preflight/standard-source")):
    hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (candidate / "capsulevision").glob("*.py")
    }
    if hashes == metadata["source_sha256"]:
        print(candidate)
        break
else:
    sys.exit("No source matches this run's checkpoint metadata.")
PY
        )
    elif [[ "$run_id" == *_weighted_* ]]; then
        printf '[%s] Smoke-testing %s\n' "$(date -Iseconds)" "$run_id"
        PYTHONPATH="$source" "$python_bin" -m capsulevision.cli smoke-training \
            --config "$config" --weights "$weights" --data-root "$data_root"
    fi
    printf '[%s] Starting %s\n' "$(date -Iseconds)" "$run_id"
    PYTHONPATH="$source" "$python_bin" -m capsulevision.cli train --config "$config" \
        --weights "$weights" --data-root "$data_root" "${resume[@]}"
}

run_one configs/resnet_ce.yaml E1_resnet_ce_s2026 "$3"
run_one configs/mamba_ce.yaml E2_mamba_ce_s2026 "$4"
run_one configs/resnet_weighted.yaml E3_resnet_weighted_s2026 "$3"
run_one configs/mamba_weighted.yaml E4_mamba_weighted_s2026 "$4"
