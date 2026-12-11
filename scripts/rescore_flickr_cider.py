#!/usr/bin/env python3
"""Rescore a saved Flickr30k zero-shot run with CIDEr (no model reload).

The original result JSON stores ``pred_raw`` and ``id`` but not the full list
of five reference captions. This script rebuilds the exact same fixed-seed
sample from ``eval.jsonl``, recomputes the corpus IDF, and rescoring the saved
predictions with CIDEr. The other three dataset results are copied unchanged
so the output directory is a complete baseline table.

Usage:
    python scripts/rescore_flickr_cider.py \
      --data-root D:/path/to/output \
      --result-json D:/path/to/results/zero_shot_n200_v2/zero_shot_flickr30k.json \
      --output-dir D:/path/to/results/zero_shot_n200_cider
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cider import build_context_from_rows  # noqa: E402
from src.metrics import score_sample  # noqa: E402

DATASETS = ["scienceqa", "vqav2", "flickr30k", "cifar100"]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sample_queries(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    if n <= 0 or n >= len(rows):
        return rows
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(rows)), n))
    return [rows[i] for i in idx]


def table_row(summary: dict[str, Any]) -> dict[str, Any]:
    kind = summary.get("metric_kind") or (
        "continuous" if summary.get("metric") == "cider" else "binary"
    )
    per_sample = summary.get("per_sample", [])
    scores = [float(r.get("score", 0.0)) for r in per_sample]
    mean_score = round(sum(scores) / len(scores), 4) if scores else 0.0
    correct = summary.get("correct")
    if correct is None:
        correct = sum(1 for r in per_sample if r.get("correct"))
    return {
        "dataset": summary["dataset"],
        "metric": summary.get("metric", ""),
        "metric_kind": kind,
        "score": mean_score,
        "accuracy": summary.get("accuracy", mean_score),
        "correct": correct if kind == "binary" else None,
        "num_samples": summary.get("num_samples", len(per_sample)),
        "empty_predictions": summary.get("empty_predictions", 0),
    }


def write_table(out_dir: Path) -> None:
    summaries = []
    for ds in DATASETS:
        path = out_dir / f"zero_shot_{ds}.json"
        if path.exists():
            summaries.append(table_row(json.loads(path.read_text(encoding="utf-8"))))
    (out_dir / "baseline_table.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = [
        "# Zero-shot baseline (four datasets)",
        "",
        "For binary metrics, Score equals accuracy and Correct / N is the number of hits. "
        "For CIDEr, Score is the mean CIDEr over queries (0-1) and Correct / N is not applicable.",
        "",
        "| Dataset | Metric | Score | Correct / N | Empty preds |",
        "|---|---|---:|---:|---:|",
    ]
    for r in summaries:
        correct_cell = f"{r['correct']}/{r['num_samples']}" if r["metric_kind"] == "binary" else "\u2014"
        md.append(
            f"| {r['dataset']} | {r['metric']} | {r['score']:.4f} | "
            f"{correct_cell} | {r['empty_predictions']} |"
        )
    (out_dir / "baseline_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="用 CIDEr 重算已保存的 Flickr30k 预测")
    p.add_argument("--data-root", required=True, help="W1 产物根目录")
    p.add_argument("--result-json", required=True, help="旧的 zero_shot_flickr30k.json")
    p.add_argument("--output-dir", required=True, help="新基线输出目录")
    p.add_argument("--seed", type=int, default=None, help="默认沿用结果文件里的 seed")
    p.add_argument("--num-samples", type=int, default=None, help="默认沿用结果文件里的样本数")
    args = p.parse_args()

    result_path = Path(args.result_json)
    saved = json.loads(result_path.read_text(encoding="utf-8"))
    seed = args.seed if args.seed is not None else int(saved.get("seed", 42))
    n = args.num_samples if args.num_samples is not None else int(
        saved.get("num_samples_arg", saved.get("num_samples", 0))
    )

    eval_rows = read_jsonl(Path(args.data_root) / "flickr30k" / "eval.jsonl")
    query_rows = sample_queries(eval_rows, n, seed)
    by_id = {str(r["id"]): r for r in query_rows}
    saved_ids = [str(r["id"]) for r in saved["per_sample"]]
    missing = [i for i in saved_ids if i not in by_id]
    if missing:
        raise SystemExit(
            f"Cannot rebuild references: {len(missing)} ids missing "
            f"(first: {missing[:5]}). Check --data-root/--seed/--num-samples."
        )

    ctx = build_context_from_rows(query_rows)
    new_results: list[dict[str, Any]] = []
    for saved_r in saved["per_sample"]:
        rec = by_id[str(saved_r["id"])]
        scored = score_sample(rec, saved_r["pred_raw"], "flickr30k", ctx)
        scored["id"] = saved_r["id"]
        new_results.append(scored)

    mean_score = sum(float(r["score"]) for r in new_results) / len(new_results) if new_results else 0.0
    summary = dict(saved)
    summary.update(
        metric="cider",
        metric_kind="continuous",
        accuracy=round(mean_score, 4),
        mean_score=round(mean_score, 4),
        correct=None,
        per_sample=new_results,
        rescore_note="CIDEr recomputed from saved predictions using the original five references",
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ds in DATASETS:
        if ds == "flickr30k":
            continue
        src = result_path.parent / f"zero_shot_{ds}.json"
        if src.exists():
            shutil.copy2(src, out_dir / src.name)
    (out_dir / "zero_shot_flickr30k.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_table(out_dir)
    print(f"Rescored {len(new_results)} Flickr30k samples: mean CIDEr = {mean_score:.4f}")
    print(f"Baseline table: {out_dir / 'baseline_table.md'}")


if __name__ == "__main__":
    main()
