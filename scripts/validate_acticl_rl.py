#!/usr/bin/env python3
"""Verify a completed joint RL run and write its training summary."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path


def summarize_held_out(path):
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    keys = {(r["query_id"], r["requested"]) for r in records}
    if len(records) != 64 or len(keys) != len(records):
        raise ValueError(f"Expected 32 distinct held-out requests per mode: {path}")
    summary = {}
    for request, mode in ((4, "fixed_4"), (None, "adaptive")):
        rows = [r for r in records if r["requested"] == request]
        scores = {}
        for dataset in ("scienceqa", "vqav2", "cifar100", "flickr30k"):
            examples = [r for r in rows if r["dataset"] == dataset]
            if len(examples) != 8:
                raise ValueError(f"Expected eight {dataset} examples in {mode}: {path}")
            scores[dataset] = math.fsum(
                (r["answer"] or {}).get("score", 0.0) for r in examples
            ) / len(examples)
        summary[mode] = {
            "requests": len(rows),
            "nonempty_commits": sum(bool(r["context_demo_ids"]) for r in rows),
            "budget_failures": sum(r["finish_reason"] == "budget_failure" for r in rows),
            "rejected_calls": sum(not call["ok"] for r in rows for call in r["steps"]),
            "mean_acquisition_tokens": math.fsum(r["tokens_acq"] for r in rows) / len(rows),
            "mean_retained_examples": math.fsum(len(r["context_demo_ids"]) for r in rows) / len(rows),
            "mean_task_score_by_dataset": scores,
        }
    return keys, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--health", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--held-out", type=Path)
    parser.add_argument("--sft-held-out", type=Path)
    args = parser.parse_args()
    if (args.held_out is None) != (args.sft_held_out is None):
        parser.error("Provide both held-out paths for a matched comparison")

    import torch
    from safetensors import safe_open

    training = json.loads(args.training.read_text())
    health = json.loads(args.health.read_text())
    updates = training["updates"]
    checkpoint = Path(training["checkpoint"])
    group_size = training["groups_per_update"]
    total_groups = 8000
    expected_updates = math.ceil(total_groups / group_size)
    expected_counts = [group_size] * (expected_updates - 1)
    expected_counts.append(total_groups - sum(expected_counts))
    if (
        not training["target_reached"]
        or training["updates_completed"] != expected_updates
        or training["queries_consumed"] != total_groups
        or [u["update"] for u in updates] != list(range(1, expected_updates + 1))
        or [u["queries"] for u in updates] != expected_counts
    ):
        raise ValueError("Training did not complete the expected pass through the RL manifest")
    if not health["target_reached"] or updates[:health["updates_completed"]] != health["updates"]:
        raise ValueError("Full training does not include the verified health-check prefix")

    state = torch.load(checkpoint / "state.pt", weights_only=True, map_location="cpu")
    recovery = state.get("recovery")
    health_config = state["config"]
    if recovery is not None:
        if (
            Path(recovery["checkpoint"]).resolve() != Path(health["checkpoint"]).resolve()
            or recovery["updates"] != health["updates_completed"]
            or recovery["previous_lr"] != health["lr"]
        ):
            raise ValueError("Recovery did not start from the verified health checkpoint")
        health_config = {
            key: value for key, value in health_config.items()
            if key not in ("lr", "suppress_visual_input_tokens")
        }
    if (
        state["updates"] != updates
        or state["queries_consumed"] != total_groups
        or not state["optimizer"]["state"]
        or len(state["rank_rng"]) != training["world_size"]
        or training.get("recovery") != recovery
        or any(training[key] != value for key, value in state["config"].items())
        or any(health[key] != value for key, value in health_config.items())
    ):
        raise ValueError("Final checkpoint state does not match the recorded training")
    with safe_open(checkpoint / "adapter_model.safetensors", framework="pt", device="cpu") as adapter:
        if not adapter.keys() or any(not torch.isfinite(adapter.get_tensor(k)).all() for k in adapter.keys()):
            raise ValueError("Final adapter is empty or contains nonfinite weights")

    finite_metrics = ("loss", "gradient_norm", "reward_sum", "answer_score_sum", "mean_abs_logprob_delta")
    if any(not math.isfinite(u[key]) for u in updates for key in finite_metrics):
        raise ValueError("Training contains nonfinite metrics")
    for u in updates:
        scale = min(1.0, max(0.0, (u["rollout_start_update"] - 100) / 100))
        if u["cost_scale"] != scale or u["trajectories"] != training["k"] * u["queries"]:
            raise ValueError(f"Cost schedule or trajectory count mismatch at update {u['update']}")

    phases = {}
    for phase, accepts in (
        ("warmup", lambda value: value == 0.0),
        ("cost_ramp", lambda value: 0.0 < value < 1.0),
        ("full_cost", lambda value: value == 1.0),
    ):
        rows = [u for u in updates if accepts(u["cost_scale"])]
        totals = {
            key: math.fsum(u[key] for u in rows) for key in (
                "queries", "trajectories", "committed", "nonempty_commits", "rejected_calls", "calls",
                "acquisition_signal_groups", "answer_signal_trajectories", "answer_count",
                "reward_sum", "answer_score_sum",
            )
        }
        phases[phase] = {"updates": len(rows), **totals}

    result = {
        "checkpoint": str(checkpoint),
        "updates_completed": expected_updates,
        "queries_consumed": total_groups,
        "resumed_after_update": health["updates_completed"],
        "learning_rate": training["lr"],
        "recovery": recovery,
        "peak_allocated_per_rank_gib": training["peak_allocated_per_rank_gib"],
        "phases": phases,
    }
    if args.held_out is not None:
        rl_keys, rl_summary = summarize_held_out(args.held_out)
        sft_keys, sft_summary = summarize_held_out(args.sft_held_out)
        if rl_keys != sft_keys:
            raise ValueError("RL and SFT held-out checks used different requests")
        result["matched_held_out"] = {"rl": rl_summary, "sft": sft_summary}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        staged = Path(directory) / args.output.name
        staged.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        staged.replace(args.output)
    print(f"Validated {total_groups} RL groups and {expected_updates} updates: {checkpoint}")


if __name__ == "__main__":
    main()
