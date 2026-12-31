#!/usr/bin/env bash
set -euo pipefail

acticl_health=checkpoints/acticl-rl-health
acticl_run=checkpoints/acticl-rl-recovered
acticl_results=results/acticl/rl
acticl_final="$acticl_run/progress/step-000889"

# Keep the original three-rank layout and wait while other jobs own the devices.
acticl_needed=3
if [[ -s "$acticl_final/state.pt" ]]; then
    acticl_needed=1
fi
while true; do
    acticl_gpu_rows=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits)
    mapfile -t acticl_idle < <(awk -F, '$2 ~ /^[[:space:]]*[0-9]+$/ && $2 <= 256 &&
        $3 ~ /^[[:space:]]*[0-9]+$/ && $3 <= 5 { print $1 }' <<< "$acticl_gpu_rows")
    if (( ${#acticl_idle[@]} >= acticl_needed )); then
        break
    fi
    printf '%s Waiting for %d idle GPUs, currently %d available\n' "$(date -Is)" \
        "$acticl_needed" "${#acticl_idle[@]}"
    sleep 45
done

if (( acticl_needed == 3 )); then
    acticl_mask=$(IFS=,; printf '%s' "${acticl_idle[*]:0:3}")
    printf '%s Continuing RL on GPUs %s\n' "$(date -Is)" "$acticl_mask"
    CUDA_VISIBLE_DEVICES="$acticl_mask" python -u -m torch.distributed.run --standalone --nproc-per-node=3 \
        scripts/train_acticl_rl.py --output "$acticl_run" --resume-from "$acticl_health/progress/step-000050" \
        --max-updates 889 --lr 2e-6
fi

CUDA_VISIBLE_DEVICES="${acticl_idle[0]}" python -u scripts/run_acticl_rollout.py --policy model \
    --adapter "$acticl_final" --split held_out --per-dataset 8 --shots 4 adaptive --batch-size 16 \
    --resume --output "$acticl_results/recovered_held_out_check.jsonl"

python -u scripts/validate_acticl_rl.py --training "$acticl_run/training.json" \
    --health "$acticl_health/training.json" --held-out "$acticl_results/recovered_held_out_check.jsonl" \
    --sft-held-out results/acticl/sft/full/held_out_check.jsonl \
    --output "$acticl_results/recovered_validation.json"
