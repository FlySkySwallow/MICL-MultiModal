#!/usr/bin/env python3
"""Verify and summarize the full matched ActICL held-out evaluation."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def compute_metrics(rows):
    size = len(rows)
    calls = [call for row in rows for call in row["steps"]]
    return {
        "requests": size,
        "mean_score": math.fsum((row["answer"] or {}).get("score", 0) for row in rows) / size,
        "nonempty_commits": sum(bool(row["context_demo_ids"]) for row in rows),
        "budget_failures": sum(row["finish_reason"] == "budget_failure" for row in rows),
        "calls": len(calls),
        "rejected_calls": sum(not call["ok"] for call in calls),
        "mean_retained_examples": math.fsum(len(row["context_demo_ids"]) for row in rows) / size,
        "mean_acquisition_tokens": math.fsum(row["tokens_acq"] for row in rows) / size,
        "mean_context_tokens": math.fsum(row["tokens_ctx"] for row in rows) / size,
    }


def summarize_model(output, model, adapter, expected, source_sha, banks_sha):
    rows = [row for shard in range(3) for row in read_rows(output / f"{model}-{shard}.jsonl")]
    covered = {(row["query_id"], row["requested"]): row["dataset"] for row in rows}
    if len(rows) != len(expected) or covered != expected:
        raise ValueError(f"Incomplete or duplicate held-out requests for {model}")
    if any(
        row["sources_sha256"] != source_sha
        or row["banks_sha256"] != banks_sha
        or Path(row["adapter"]).resolve() != Path(adapter).resolve()
        for row in rows
    ):
        raise ValueError(f"Unexpected data or checkpoint provenance for {model}")
    groups = defaultdict(list)
    for row in rows:
        groups[row["requested"], row["dataset"]].append(row)
    summary = {"fixed_4": {}, "adaptive": {}}
    for (request, dataset), items in sorted(groups.items(), key=lambda item: (item[0][0] is None, item[0][1])):
        mode = "fixed_4" if request == 4 else "adaptive"
        summary[mode][dataset] = compute_metrics(items)
    return summary


def write_report(path, result):
    staged = path.with_name(f".{path.name}.tmp")
    staged.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    variants = ("joint_control", "without_acquisition", "without_answering", "rl_only")
    mode.add_argument("--ablation", choices=variants)
    mode.add_argument("--ablation-summary", action="store_true")
    args = parser.parse_args()
    output = Path("results/acticl/evaluation")
    if args.ablation_summary:
        matched = json.loads((output / "comparison.json").read_text())
        base_scores = {r["dataset"]: r["mean_score"] for r in matched["baselines"] if r["mode"] == "none"}
        directory = output / "ablation"
        runs = {variant: json.loads((directory / f"{variant}.json").read_text()) for variant in variants}
        control = runs["joint_control"]["modes"]
        deltas = {
            variant: {
                mode: {dataset: scores["mean_score"] - control[mode][dataset]["mean_score"]
                       for dataset, scores in datasets.items()}
                for mode, datasets in runs[variant]["modes"].items()
            }
            for variant in variants if variant != "joint_control"
        }
        write_report(directory / "comparison.json", {
            "queries": matched["queries"], "base_zero_shot": base_scores, "sft_only": matched["models"]["sft"],
            "original_joint_rl": matched["models"]["joint_rl"], "matched_runs": runs,
            "score_delta_vs_joint_control": deltas,
        })
        return
    source_dir = Path("data/acticl")
    manifest = read_rows(source_dir / "held_out.jsonl")
    expected = {(row["id"], request): row["dataset"] for row in manifest for request in (4, None)}
    if len(manifest) != 8000 or len(expected) != 16000:
        raise ValueError("Expected 8,000 distinct held-out questions")
    bank_config = json.loads((source_dir / "banks/metadata.json").read_text())
    source_sha = hashlib.sha256((source_dir / "sources.json").read_bytes()).hexdigest()
    banks_sha = bank_config["banks_sha256"]
    if args.ablation:
        run = Path("checkpoints") / "acticl-ablation" / args.ablation
        training = json.loads((run / "training.json").read_text())
        adapter = run / "progress/step-000889"
        updates = training["updates"]
        if (
            training["ablation"] != args.ablation or training["queries_consumed"] != 8000
            or [u["update"] for u in updates] != list(range(1, 890))
            or Path(training["checkpoint"]).resolve() != adapter.resolve()
            or training["sources_sha256"] != source_sha or training["banks_sha256"] != banks_sha
        ):
            raise ValueError(f"Mismatched training record for {args.ablation}")
        output = output / "ablation"
        metrics = summarize_model(output, args.ablation, adapter, expected, source_sha, banks_sha)
        write_report(output / f"{args.ablation}.json", {
            "queries": len(manifest), "checkpoint": str(adapter), "learning_rate": training["lr"],
            "optimizer_steps": sum(u["nonzero_advantage_tokens"] > 0 for u in updates),
            "modes": metrics,
        })
        print(f"Verified {args.ablation} evaluations for {len(manifest)} held-out questions.")
        return

    summary = {}
    for model, adapter in (
        ("joint_rl", "checkpoints/acticl-rl-recovered/progress/step-000889"),
        ("sft", "checkpoints/acticl-sft-full"),
    ):
        summary[model] = summarize_model(output, model, adapter, expected, source_sha, banks_sha)

    baselines = json.loads(Path("results/acticl/baselines/baseline_table.json").read_text())
    if any(row["sources_sha256"] != source_sha for row in baselines):
        raise ValueError("Baseline results used a different data manifest")
    result = {"queries": len(manifest), "models": summary, "baselines": baselines}
    write_report(output / "comparison.json", result)
    print(f"Verified fixed and adaptive evaluations for {len(manifest)} held-out questions.")


if __name__ == "__main__":
    main()
