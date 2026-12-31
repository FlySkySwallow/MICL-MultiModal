#!/usr/bin/env bash
set -euo pipefail

stage4=results/acticl/rl/recovered_validation.json
final_adapter=checkpoints/acticl-rl-recovered/progress/step-000889
stage5=results/acticl/evaluation
mkdir -p "$stage5"
exec 9>"$stage5/run.lock"
if ! flock -n 9; then
    printf '%s Stage 5 launcher is already running.\n' "$(date -Is)"
    exit 0
fi

stage4_verified() {
    python - "$stage4" "$final_adapter" <<'PY'
import json
import sys
from pathlib import Path

validation, checkpoint = map(Path, sys.argv[1:])
if not validation.is_file():
    sys.exit(1)
result = json.loads(validation.read_text())
comparison = result.get("matched_held_out", {})
ready = (
    result["updates_completed"] == 889
    and result["queries_consumed"] == 8000
    and Path(result["checkpoint"]).resolve() == checkpoint.resolve()
    and (checkpoint / "adapter_model.safetensors").is_file()
    and all(comparison.get(model, {}).get(mode, {}).get("requests") == 32
            for model in ("rl", "sft") for mode in ("fixed_4", "adaptive"))
)
sys.exit(0 if ready else 1)
PY
}

while ! stage4_verified; do
    state=$(systemctl --user show -p ActiveState --value acticl-rl-recovery.service || true)
    if stage4_verified; then
        break
    fi
    case "$state" in
        active|activating|reloading|deactivating)
            printf '%s Stage 4 still running. Next check in 10 minutes.\n' "$(date -Is)"
            sleep 600
            ;;
        *)
            printf '%s Completing pending stage 4 work.\n' "$(date -Is)"
            bash scripts/run_acticl_rl_recovery.sh
            stage4_verified || exit 1
            ;;
    esac
done

printf '%s Stage 4 verified. Starting full held-out evaluation.\n' "$(date -Is)"
for model in joint_rl sft; do
    adapter="$final_adapter"
    if [[ "$model" == sft ]]; then
        adapter=checkpoints/acticl-sft-full
    fi
    pids=()
    worker_gpus=()
    used_gpus=,
    for shard in 0 1 2; do
        output="$stage5/$model-$shard.jsonl"
        if [[ -s "$output" ]]; then
            continue
        fi
        while true; do
            gpu_rows=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits)
            gpu=$(awk -F, -v used="${used_gpus:-,}" '
                $2 ~ /^[[:space:]]*[0-9]+$/ && $2 <= 256 &&
                $3 ~ /^[[:space:]]*[0-9]+$/ && $3 <= 5 && index(used, "," $1 ",") == 0 {
                    print $1; exit
                }' <<< "$gpu_rows")
            [[ -n "$gpu" ]] && break
            printf '%s Waiting for an idle GPU for %s shard %d.\n' "$(date -Is)" "$model" "$shard"
            sleep 600
            # Previously started workers may have released their GPUs.
            used_gpus=,
            for i in "${!pids[@]}"; do
                if kill -0 "${pids[i]}" 2>/dev/null; then
                    used_gpus+="${worker_gpus[i]},"
                fi
            done
        done
        printf '%s Launching %s shard %d on GPU %s.\n' "$(date -Is)" "$model" "$shard" "$gpu"
        CUDA_VISIBLE_DEVICES="$gpu" python -u scripts/run_acticl_rollout.py --adapter "$adapter" \
            --split held_out --per-dataset 8000 --shots 4 adaptive --batch-size 16 --resume \
            --num-shards 3 --shard-index "$shard" --output "$output" \
            >> "$stage5/$model-$shard.log" 2>&1 &
        pids+=("$!")
        worker_gpus+=("$gpu")
        used_gpus="${used_gpus:-,}$gpu,"
    done
    failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    (( failed == 0 )) || exit 1
done

python -u scripts/summarize_acticl_stage5.py
