"""Read the published benchmark summaries without loading any models."""

from __future__ import annotations

import json
from pathlib import Path

from demo.datasets import DATASETS, RESULTS, ROOT

EVALUATION = RESULTS / "evaluation"
ABLATIONS = ("joint_control", "without_acquisition", "without_answering", "rl_only")
MODELS = ("sft", "joint_rl")
MODES = ("fixed_4", "adaptive")
RESOURCE_KEYS = (
    "requests", "mean_score", "nonempty_commits", "budget_failures", "calls", "rejected_calls",
    "mean_retained_examples", "mean_acquisition_tokens", "mean_context_tokens",
)


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def mode_scores(modes):
    return {
        mode: {
            dataset: {key: row[key] for key in RESOURCE_KEYS}
            for dataset, row in modes.get(mode, {}).items()
            if dataset in DATASETS
        }
        for mode in MODES
    }


def ablation_result(variant):
    folder = EVALUATION / "ablation"
    report = read_json(folder / f"{variant}.json")
    if report is not None:
        return {
            "status": "complete", "optimizer_steps": report["optimizer_steps"],
            "modes": mode_scores(report["modes"]),
        }

    training = read_json(ROOT / "checkpoints" / "acticl-ablation" / variant / "training.json")
    completed_shards = sum((folder / f"{variant}-{shard}.jsonl").is_file() for shard in range(3))
    started_evaluation = completed_shards or any(
        (folder / f"{variant}-{shard}.jsonl.parts" / "manifest.json").is_file()
        for shard in range(3)
    )
    status = "pending"
    if started_evaluation:
        status = "evaluating"
    elif training and training["target_reached"] and training["queries_consumed"] == 8000:
        status = "awaiting_evaluation"
    elif training:
        status = "training"
    return {
        "status": status, "saved_steps": training["updates_completed"] if training else 0,
        "completed_shards": completed_shards, "modes": {},
    }


def load_results():
    comparison = read_json(EVALUATION / "comparison.json") or {}
    baselines = comparison.get("baselines")
    if baselines is None:
        baselines = read_json(RESULTS / "baselines" / "baseline_table.json") or []
    return {
        "queries": comparison.get("queries"),
        "datasets": {
            key: {"label": label, "task": task, "metric": metric}
            for key, (label, task, metric) in DATASETS.items()
        },
        "models": {
            model: mode_scores(comparison.get("models", {}).get(model, {}))
            for model in MODELS
        },
        "baselines": [
            {key: row[key] for key in ("mode", "dataset", "top_k", "num_samples", "mean_score")}
            for row in baselines
            if row["dataset"] in DATASETS and row["mode"] in ("none", "random", "retrieve")
        ],
        "ablations": {variant: ablation_result(variant) for variant in ABLATIONS},
    }
