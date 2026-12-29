#!/usr/bin/env bash
# Continue the ActICL SFT stage with the verified pilot adapter as the collector.
set -Eeuo pipefail
cd "$(dirname "$0")/.."

acticl_mode=${1:---full}
case "$acticl_mode" in
    --full | --collection-only | --training-only) test "$#" -le 1 ;;
    --shard-only) test "$#" -eq 2 && [[ "$2" =~ ^[0-2]$ ]] ;;
    *) echo "Usage: $0 [--collection-only | --training-only | --shard-only N]" >&2; exit 2 ;;
esac
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to the GPU indices for this run}"
IFS=',' read -r -a acticl_devices <<< "$CUDA_VISIBLE_DEVICES"
acticl_device_count=${#acticl_devices[@]}
if (( acticl_device_count < 1 || acticl_device_count > 3 ||
      acticl_device_count != $(printf '%s\n' "${acticl_devices[@]}" | sort -u | wc -l) )) ||
   { [[ "$acticl_mode" == --training-only || "$acticl_mode" == --full ]] &&
      (( acticl_device_count != 3 )); } ||
   { [[ "$acticl_mode" == --shard-only ]] && (( acticl_device_count != 1 )); }; then
    echo "Training needs three GPUs, and one standalone shard needs one GPU." >&2
    exit 2
fi

export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}

acticl_dir=results/acticl/sft/full
acticl_final=checkpoints/acticl-sft-full
mkdir -p "$acticl_dir"
acticl_outputs=()
for acticl_rank in 0 1 2; do
    acticl_outputs+=("$acticl_dir/shard-$acticl_rank.jsonl")
done

acticl_collect_shard() {
    local rank=$1 device=$2
    if [[ -s "${acticl_outputs[$rank]}" ]]; then
        printf 'Using finalized shard %s\n' "$rank"
        return 0
    fi
    CUDA_VISIBLE_DEVICES="$device" python -u scripts/run_acticl_rollout.py \
        --policy model --adapter checkpoints/acticl-sft-pilot --query-offset 24 --per-dataset 1600 \
        --shots 4 adaptive --alternate-shots --trajectories 4 --answer-samples 2 \
        --temperature 0.65 --batch-size 24 --resume --accepted-target 1400 \
        --num-shards 3 --shard-index "$rank" --seed "$((2026 + rank))" \
        --output "${acticl_outputs[$rank]}" >> "$acticl_dir/shard-$rank.log" 2>&1
}
if [[ "$acticl_mode" == --shard-only ]]; then
    acticl_collect_shard "$2" "${acticl_devices[0]}"
    exit 0
fi

exec 9>"$acticl_dir/run.lock"
flock -n 9
acticl_phase=preflight
trap 'printf "failed:%s\n" "$acticl_phase" > "$acticl_dir/status.txt"' ERR
if [[ "$acticl_mode" != --training-only ]]; then
    acticl_phase=collection
    printf '%s\n' "$acticl_phase" > "$acticl_dir/status.txt"

    acticl_pids=()
    for ((acticl_slot=0; acticl_slot<acticl_device_count; acticl_slot++)); do
        (
            for ((acticl_rank=acticl_slot; acticl_rank<3; acticl_rank+=acticl_device_count)); do
                acticl_collect_shard "$acticl_rank" "${acticl_devices[$acticl_slot]}"
            done
        ) &
        acticl_pids+=("$!")
    done
    acticl_failed=0
    for acticl_pid in "${acticl_pids[@]}"; do
        wait "$acticl_pid" || acticl_failed=1
    done
    test "$acticl_failed" -eq 0

    acticl_phase=filtering
    printf '%s\n' "$acticl_phase" > "$acticl_dir/status.txt"
    python -u scripts/build_acticl_sft.py --rollouts \
        results/acticl/sft/adapted_seed_attempts.jsonl results/acticl/sft/adapted_batch_check.jsonl \
        "${acticl_outputs[@]}" --target-pairs 4000 --out data/acticl/sft.jsonl \
        >> "$acticl_dir/filter.log" 2>&1

fi

if [[ "$acticl_mode" == --collection-only ]]; then
    printf 'awaiting_training_gpus\n' > "$acticl_dir/status.txt"
    exit 0
fi

acticl_phase=training
printf '%s\n' "$acticl_phase" > "$acticl_dir/status.txt"
test -s data/acticl/sft.jsonl
test "$(wc -l < data/acticl/sft.jsonl)" -eq 4000
if [[ ! -f "$acticl_final/training.json" || ! -f "$acticl_final/adapter_model.safetensors" ]]; then
    python -u -m torch.distributed.run --standalone --nproc-per-node=3 scripts/train_acticl_sft.py \
        --sft-data data/acticl/sft.jsonl --output "$acticl_final" --epochs 2 --grad-accum 5 --turn-batch-size 2 \
        >> "$acticl_dir/train.log" 2>&1
fi

acticl_phase=validation
printf '%s\n' "$acticl_phase" > "$acticl_dir/status.txt"
CUDA_VISIBLE_DEVICES="${acticl_devices[0]}" python -u scripts/run_acticl_rollout.py \
    --policy model --adapter "$acticl_final" --split held_out --per-dataset 8 --shots 4 adaptive \
    --batch-size 16 --resume --output "$acticl_dir/held_out_check.jsonl" >> "$acticl_dir/validation.log" 2>&1

python - "$acticl_dir" <<'PY'
import json
import math
import sys
from collections import Counter
from pathlib import Path

from src.acticl.bank import file_hash, read_jsonl

out = Path(sys.argv[1])
data = Path("data/acticl/sft.jsonl")
pairs = list(read_jsonl(data))
training = json.loads(Path("checkpoints/acticl-sft-full/training.json").read_text())
validation = list(read_jsonl(out / "held_out_check.jsonl"))
assert training["world_size"] == 3 and training["sft_sha256"] == file_hash(data)
assert len(pairs) == training["training_pairs"] == 4000
assert len(training["updates"]) == 2 * math.ceil(4000 / training["global_batch"])
assert sum(row["pairs"] for row in training["updates"]) == 8000
assert all(math.isfinite(row["loss"]) and math.isfinite(row["gradient_norm"]) for row in training["updates"])
assert len(validation) == 64 and len({row["query_id"] for row in validation}) == 32
assert all(row["split"] == "held_out" for row in validation)
assert {row["query_id"] for row in pairs}.isdisjoint(row["query_id"] for row in validation)

report = {"training_pairs": len(pairs), "optimizer_updates": len(training["updates"]),
          "training_pairs_by_dataset": Counter(row["dataset"] for row in pairs), "held_out": {}}
for name, count in (("fixed_4", 4), ("adaptive", None)):
    rows = [row for row in validation if row["requested"] == count]
    report["held_out"][name] = {
        "requests": len(rows),
        "answered": sum(row["answer"] is not None for row in rows),
        "mean_retained_examples": math.fsum(len(row["context_demo_ids"]) for row in rows) / len(rows),
        "mean_acquisition_tokens": math.fsum(row["tokens_acq"] for row in rows) / len(rows),
        "nonempty_commits": sum(bool(row["context_demo_ids"]) for row in rows),
        "budget_failures": sum(row["finish_reason"] == "budget_failure" for row in rows),
        "rejected_actions": sum(not step["ok"] for row in rows for step in row["steps"]),
        "mean_task_score_by_dataset": {
            ds: math.fsum((row["mean_task_score"] or 0.0) for row in rows if row["dataset"] == ds)
            / sum(row["dataset"] == ds for row in rows) for ds in sorted({row["dataset"] for row in rows})
        },
    }
datasets = sorted({row["dataset"] for row in validation})
report["matched_baselines"] = {}
for mode, shots in (("none", 0), ("random", 4), ("retrieve", 4)):
    metrics = {}
    for ds in datasets:
        ids = {row["query_id"] for row in validation if row["dataset"] == ds}
        path = Path(f"results/acticl/baselines/{mode}/{ds}_{mode}_k{shots}.json")
        baseline = json.loads(path.read_text())
        assert not baseline["dry_run"] and baseline["sources_sha256"] == training["sources_sha256"]
        if shots:
            assert baseline["banks_sha256"] == training["banks_sha256"]
        matched = [item for item in baseline["per_sample"] if item["id"] in ids]
        assert len(matched) == len(ids) and {item["id"] for item in matched} == ids
        metrics[ds] = {"queries": len(ids), "metric": baseline["metric"],
                       "mean_task_score": math.fsum(item["score"] for item in matched) / len(ids)}
    report["matched_baselines"][mode] = metrics
(out / "validation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
PY
printf 'complete\n' > "$acticl_dir/status.txt"
