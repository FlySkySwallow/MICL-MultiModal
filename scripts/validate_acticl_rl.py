#!/usr/bin/env python3
"""Verify a completed joint RL run and write its training summary."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--health", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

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
    if (
        state["updates"] != updates
        or state["queries_consumed"] != total_groups
        or not state["optimizer"]["state"]
        or len(state["rank_rng"]) != training["world_size"]
        or any(training[key] != value or health[key] != value for key, value in state["config"].items())
    ):
        raise ValueError("Final checkpoint state does not match the recorded training")
    with safe_open(checkpoint / "adapter_model.safetensors", framework="pt", device="cpu") as adapter:
        if not adapter.keys():
            raise ValueError("Final adapter has no tensors")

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
        "peak_allocated_per_rank_gib": training["peak_allocated_per_rank_gib"],
        "phases": phases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        staged = Path(directory) / args.output.name
        staged.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        staged.replace(args.output)
    print(f"Validated {total_groups} RL groups and {expected_updates} updates: {checkpoint}")


if __name__ == "__main__":
    main()
