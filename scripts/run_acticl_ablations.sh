#!/usr/bin/env bash
set -euo pipefail

results=results/acticl/evaluation/ablation
mkdir -p "$results"
lane=${1:-serial}
case "$lane" in
    serial)
        variants=(without_acquisition without_answering joint_control rl_only)
        allowed_gpus=
        ;;
    first)
        variants=(without_acquisition rl_only)
        allowed_gpus=,0,1,2,
        ;;
    second)
        variants=(without_answering joint_control)
        allowed_gpus=,3,4,5,
        ;;
    rear)
        variants=(without_acquisition without_answering joint_control rl_only)
        allowed_gpus=,3,4,5,
        ;;
    parallel)
        ;;
    *)
        printf 'Unknown ablation queue: %s\n' "$lane" >&2
        exit 2
        ;;
esac
lock="$results/run-$lane.lock"
[[ "$lane" != serial ]] || lock="$results/run.lock"
exec 9>"$lock"
flock -n 9 || exit 0
test -s results/acticl/evaluation/comparison.json
test -s results/acticl/rl/recovered_validation.json

recent_first_checkpoint() {
    python - <<'PY'
import json
import sys
import time
from pathlib import Path

report = Path("checkpoints/acticl-ablation/without_acquisition/training.json")
if not report.is_file() or time.time() - report.stat().st_mtime > 45:
    sys.exit(1)
data = json.loads(report.read_text())
checkpoint = Path(data["checkpoint"])
sys.exit(0 if data["updates_completed"] >= 12 and (checkpoint / "state.pt").is_file() else 1)
PY
}

if [[ "$lane" == parallel ]]; then
    # The second trio can start while the first trio reaches a safe handover point.
    bash "${BASH_SOURCE[0]}" second &
    second_pid=$!
    printf '%s Waiting for a fresh checkpoint before replacing the serial queue.\n' "$(date -Is)"
    while systemctl --user is-active --quiet acticl-ablations.service; do
        if recent_first_checkpoint; then
            grep -F 'INFO Saved update ' "$results/without_acquisition-train.log" | tail -n 1
            systemctl --user stop acticl-ablations.service
            break
        fi
        sleep 3
    done
    bash "${BASH_SOURCE[0]}" first &
    first_pid=$!
    failed=0
    wait "$first_pid" || failed=1
    wait "$second_pid" || failed=1
    (( failed == 0 ))
    python -u scripts/summarize_acticl_stage5.py --ablation-summary
    exit 0
fi

if [[ "$lane" == rear ]]; then
    # Let the existing worker finish its training and evaluation on these GPUs.
    exec 8>>"$results/run-second.lock"
    if ! flock -n 8; then
        printf '%s Waiting for the running GPU 3–5 worker before taking over.\n' "$(date -Is)"
        flock 8
    fi
    printf '%s Remaining variants restricted to GPUs 3,4,5.\n' "$(date -Is)"
fi

wait_for_gpus() {
    local rows
    while true; do
        rows=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits) || return 1
        mapfile -t devices < <(awk -F, -v allow="$allowed_gpus" '
            $2 ~ /^[[:space:]]*[0-9]+$/ && $2 <= 256 &&
            $3 ~ /^[[:space:]]*[0-9]+$/ && $3 <= 5 &&
            (allow == "" || index(allow, "," $1 ",") != 0) { print $1 }' <<< "$rows")
        if (( ${#devices[@]} >= 3 )); then
            return 0
        fi
        printf '%s Waiting for three idle GPUs.\n' "$(date -Is)"
        sleep 60
    done
}

run_variant() {
    local variant=$1 checkpoint adapter mask shard output pid failed
    local -a pids=()
    checkpoint="checkpoints/acticl-ablation/$variant"
    adapter="$checkpoint/progress/step-000889"

    if [[ ! -s "$adapter/adapter_model.safetensors" || ! -s "$checkpoint/training.json" ]]; then
        wait_for_gpus || return 1
        mask=$(IFS=,; printf '%s' "${devices[*]:0:3}")
        printf '%s Training %s on GPUs %s.\n' "$(date -Is)" "$variant" "$mask"
        CUDA_VISIBLE_DEVICES="$mask" python -u -m torch.distributed.run --standalone --nproc-per-node=3 \
            scripts/train_acticl_rl.py --ablation "$variant" --max-updates 889 --lr 2e-6 \
            --output "$checkpoint" >> "$results/$variant-train.log" 2>&1 || return 1
    fi

    for shard in 0 1 2; do
        if [[ ! -s "$results/$variant-$shard.jsonl" ]]; then
            wait_for_gpus || return 1
            break
        fi
    done
    for shard in 0 1 2; do
        output="$results/$variant-$shard.jsonl"
        [[ -s "$output" ]] && continue
        printf '%s Evaluating %s shard %d on GPU %s.\n' "$(date -Is)" "$variant" "$shard" "${devices[shard]}"
        CUDA_VISIBLE_DEVICES="${devices[shard]}" python -u scripts/run_acticl_rollout.py \
            --adapter "$adapter" --split held_out --per-dataset 8000 --shots 4 adaptive --batch-size 16 \
            --resume --num-shards 3 --shard-index "$shard" --output "$output" \
            >> "$results/$variant-$shard.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    (( failed == 0 )) || return 1
    python -u scripts/summarize_acticl_stage5.py --ablation "$variant"
}

failed_variants=0
for variant in "${variants[@]}"; do
    [[ -s "$results/$variant.json" ]] && continue
    if ! run_variant "$variant"; then
        printf '%s Retrying %s from saved progress.\n' "$(date -Is)" "$variant"
        sleep 60
        if ! run_variant "$variant"; then
            printf '%s %s failed after retry. Continuing the remaining variants.\n' "$(date -Is)" "$variant"
            failed_variants=$((failed_variants + 1))
        fi
    fi
done
(( failed_variants == 0 ))
if [[ "$lane" == serial || "$lane" == rear ]]; then
    python -u scripts/summarize_acticl_stage5.py --ablation-summary
fi
