#!/usr/bin/env bash
# Run Step 3 to its validated checkpoint, reusing atomically saved shards and updates.
set -Eeuo pipefail
cd "$(dirname "$0")/.."

acticl_dir=results/acticl/sft/full
mkdir -p "$acticl_dir"
acticl_status="$acticl_dir/finish_status.txt"

acticl_set_status() {
    local current
    current=$(cat "$acticl_status" 2>/dev/null || true)
    if [[ "$current" != "$1" ]]; then
        printf '%s\n' "$1" > "$acticl_status"
        printf '%s %s\n' "$(date -Is)" "$1"
    fi
}

acticl_phase() {
    cat "$acticl_dir/status.txt" 2>/dev/null || true
}

acticl_runner_busy() {
    ! flock -n "$acticl_dir/run.lock" true
}

acticl_idle_devices() {
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits |
        awk -F, -v shared="${ACTICL_SHARED_GPU:-}" '
            $2 !~ /RTX 4090/ { next }
            $3 + 0 < 512 && $5 + 0 < 5 {
                if (count < 3) { print $1; count++ }
                next
            }
            shared != "" && $1 == shared && $4 - $3 >= 24576 { candidate = $1 }
            END { if (count < 3 && candidate != "") print candidate }
        '
}

if [[ ${1:-} == --assist-shard-2 ]]; then
    acticl_shared=${ACTICL_SHARED_GPU:?Set ACTICL_SHARED_GPU to the approved device index}
    [[ "$acticl_shared" =~ ^[0-9]+$ ]]
    exec 8>"$acticl_dir/assist-shard-2.lock"
    flock -n 8
    acticl_status="$acticl_dir/assist_status.txt"
    while [[ ! -s "$acticl_dir/shard-2.jsonl" ]]; do
        if nvidia-smi -i "$acticl_shared" --query-gpu=memory.used,memory.total \
            --format=csv,noheader,nounits |
            awk -F, 'NF == 2 && $2 - $1 >= 24576 {ready=1} END {exit !ready}'; then
            acticl_set_status "running:shard-2:gpu=$acticl_shared"
            if CUDA_VISIBLE_DEVICES="$acticl_shared" bash scripts/run_acticl_sft_full.sh --shard-only 2; then
                break
            fi
            acticl_set_status failed:shard-2
            exit 1
        fi
        acticl_set_status "waiting_for_gpu_${acticl_shared}_capacity"
        sleep 45
    done
    test -s "$acticl_dir/shard-2.jsonl"
    acticl_set_status complete
    exit 0
fi
test "$#" -eq 0
exec 8>"$acticl_dir/finish.lock"
flock -n 8

acticl_handoff_attempted=0
acticl_maybe_handoff_shard2() {
    local device=${ACTICL_SHARD2_HANDOFF_GPU:-}
    if [[ -z "$device" || -z "${ACTICL_SHARED_GPU:-}" || $(acticl_phase) != collection ]] ||
       (( acticl_handoff_attempted )) ||
       [[ ! -s "$acticl_dir/shard-1.jsonl" || -s "$acticl_dir/shard-2.jsonl" ]]; then
        return 0
    fi
    if ! nvidia-smi -i "$device" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, 'NF == 2 && $1 + 0 < 512 && $2 + 0 < 5 {ready=1} END {exit !ready}'; then
        return 0
    fi
    acticl_handoff_attempted=1
    if systemctl --user is-active --quiet acticl-sft-shard2.service; then
        # Only this workspace's auxiliary collector is stopped. Published
        # batches stay on disk and the exclusive GPU resumes that prefix.
        systemctl --user stop acticl-sft-shard2.service
    fi
    printf 'running:shard-2:gpu=%s\n' "$device" > "$acticl_dir/assist_status.txt"
    acticl_set_status "running:shard-2-handoff:gpu=$device"
    if CUDA_VISIBLE_DEVICES="$device" bash scripts/run_acticl_sft_full.sh --shard-only 2; then
        printf 'complete\n' > "$acticl_dir/assist_status.txt"
    else
        printf 'failed:shard-2-handoff\n' > "$acticl_dir/assist_status.txt"
    fi
}

acticl_run_stage() {
    local mode=$1 allow_retry=$2
    local needed=1
    if [[ "$mode" == --training-only ]]; then
        needed=3
    fi
    local attempts=0
    local -a acticl_available
    while :; do
        # The collection service may still be finishing its atomically saved
        # filter output, even after the file becomes visible.
        if acticl_runner_busy; then
            acticl_set_status waiting_for_active_runner
            sleep 45
            continue
        fi
        mapfile -t acticl_available < <(acticl_idle_devices)
        if (( ${#acticl_available[@]} < needed )); then
            acticl_set_status "waiting_for_${needed}_idle_gpus"
            sleep 45
            continue
        fi
        local acticl_mask
        acticl_mask=$(IFS=,; printf '%s' "${acticl_available[*]}")
        acticl_set_status "running:${mode#--}:gpus=$acticl_mask"
        if CUDA_VISIBLE_DEVICES="$acticl_mask" bash scripts/run_acticl_sft_full.sh "$mode"; then
            return 0
        fi
        attempts=$((attempts + 1))
        if (( attempts > allow_retry )); then
            acticl_set_status "failed:${mode#--}"
            return 1
        fi
        acticl_set_status "retrying:${mode#--}"
        sleep 45
    done
}

if [[ $(acticl_phase) == complete && -s "$acticl_dir/validation.json" ]]; then
    acticl_set_status complete
    exit 0
fi

while acticl_runner_busy; do
    acticl_maybe_handoff_shard2
    if ! acticl_runner_busy; then
        break
    fi
    acticl_set_status waiting_for_active_runner
    sleep 45
done

if [[ ! -s data/acticl/sft.jsonl || ! -s data/acticl/sft.summary.json ]]; then
    acticl_run_stage --collection-only 1
fi
if [[ $(acticl_phase) != complete || ! -s "$acticl_dir/validation.json" ]]; then
    acticl_run_stage --training-only 1
fi

test "$(acticl_phase)" = complete
test -s "$acticl_dir/validation.json"
test -s checkpoints/acticl-sft-full/adapter_model.safetensors
acticl_set_status complete
