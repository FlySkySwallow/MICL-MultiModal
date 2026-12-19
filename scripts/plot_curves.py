#!/usr/bin/env python3
"""W3 plots from the k-ablation table.

Produces:
  - one accuracy-k plot per binary dataset (scienceqa/vqav2/cifar100) and a
    CIDEr-k plot for flickr30k; plus a combined figure with all four.
  - a task-spectrum plot: retrieval net gain Delta = retrieve(k=4) - none
    versus task openness (closed classification -> open generation).

Reads ``ablation_table.json`` written by eval_k_ablation.py. Pure matplotlib,
CPU only, no model / CLIP. Works on dry-run output for layout verification.

Usage:
    python scripts/plot_curves.py \
      --table D:/path/to/results/w3/ablation_table.json \
      --output-dir D:/path/to/results/w3/figures
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATASETS = ["cifar100", "scienceqa", "vqav2", "flickr30k"]
# Task openness: closed classification -> multiple choice -> open short answer
# -> free-form caption generation (used only for x-axis ordering in spectrum).
OPENNESS = {"cifar100": 1, "scienceqa": 2, "vqav2": 3, "flickr30k": 4}
METRIC_LABEL = {
    "exact_match": "Accuracy",
    "class_token_recall": "Accuracy",
    "cider": "CIDEr",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="W3 k 消融曲线与任务谱系图")
    p.add_argument("--table", required=True, help="eval_k_ablation.py 产出的 ablation_table.json")
    p.add_argument("--output-dir", default="results/w3_k_ablation/figures")
    p.add_argument("--spectrum-k", type=int, default=4, help="谱系图 Delta 取哪个 k（默认 4）")
    return p.parse_args()


def load_table(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def by_dataset(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[int, dict[str, Any]]]]:
    out: dict[str, dict[str, dict[int, dict[str, Any]]]] = defaultdict(
        lambda: {"none": {}, "retrieve": {}}
    )
    for r in rows:
        out[r["dataset"]][r["mode"]][int(r["k"])] = r
    return out


def plot_one(
    ds: str,
    modes: dict[str, dict[int, dict[str, Any]]],
    out_dir: Path,
    metric_label: str,
) -> None:
    none = modes["none"].get(0)
    ret = modes["retrieve"]
    ks = sorted(ret)
    if not ks:
        return
    xs = [0] + ks
    none_score = none["score"] if none else 0.0
    ys = [none_score] + [ret[k]["score"] for k in ks]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, ys, marker="o", color="#c0392b", label="retrieve")
    ax.axhline(none_score, linestyle="--", color="#555555", label=f"none ({none_score:.3f})")
    ax.set_xlabel("k (number of in-context demos; 0 = zero-shot)")
    ax.set_ylabel(metric_label)
    ax.set_title(f"{ds}: {metric_label} vs k")
    ax.set_xticks(xs)
    lo = max(0.0, min(ys) - 0.05)
    hi = 1.05 if metric_label == "Accuracy" else max(ys) * 1.25 + 0.02
    ax.set_ylim(lo, max(hi, max(ys) + 0.05))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"k_curve_{ds}.png", dpi=150)
    plt.close(fig)


def plot_combined(
    grouped: dict[str, dict[str, dict[int, dict[str, Any]]]], out_dir: Path
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {"cifar100": "#1f77b4", "scienceqa": "#2ca02c", "vqav2": "#ff7f0e", "flickr30k": "#9467bd"}
    for ds in DATASETS:
        if ds not in grouped:
            continue
        modes = grouped[ds]
        none = modes["none"].get(0)
        ret = modes["retrieve"]
        ks = sorted(ret)
        if not ks:
            continue
        base = none["score"] if none else 0.0
        # Normalize each dataset to its own zero-shot baseline (relative gain).
        xs = [0] + ks
        ys = [0.0] + [round(ret[k]["score"] - base, 4) for k in ks]
        ax.plot(xs, ys, marker="o", color=colors.get(ds, "#333"), label=ds)
    ax.axhline(0, color="#888", linewidth=1)
    ax.set_xlabel("k (0 = zero-shot baseline)")
    ax.set_ylabel("Score gain over zero-shot (dataset-normalized)")
    ax.set_title("Retrieval MICL: gain vs number of demos")
    ax.set_xticks([0, 1, 2, 4, 8])
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "k_curve_combined.png", dpi=150)
    plt.close(fig)


def plot_spectrum(
    grouped: dict[str, dict[str, dict[int, dict[str, Any]]]], out_dir: Path, k: int
) -> None:
    xs: list[int] = []
    ys: list[float] = []
    labels: list[str] = []
    for ds in DATASETS:
        if ds not in grouped:
            continue
        modes = grouped[ds]
        none = modes["none"].get(0)
        ret_k = modes["retrieve"].get(k)
        if not none or not ret_k:
            continue
        xs.append(OPENNESS[ds])
        ys.append(round(ret_k["score"] - none["score"], 4))
        labels.append(ds)

    if not xs:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(xs, ys, marker="s", color="#c0392b", linewidth=2)
    for x, y, lab in zip(xs, ys, labels):
        ax.annotate(f"{lab}\n{y:+.2f}", (x, y), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=9)
    ax.axhline(0, color="#888", linestyle="--")
    # Leave headroom so the top/bottom annotations and title do not overlap.
    ax.set_ylim(min(ys) - 0.06, max(ys) + 0.12)
    ax.set_xlim(0.6, 4.4)
    ax.set_title("Task spectrum: does retrieval help less as tasks get more open?", pad=16)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["closed\nclass", "multi\nchoice", "open\nshort-ans", "free\ncaption"])
    ax.set_xlabel("Task openness (closed classification -> open generation)")
    ax.set_ylabel(f"Retrieval net gain  Δ (k={k}) − none")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"task_spectrum_k{k}.png", dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    table_path = Path(args.table)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_table(table_path)
    grouped = by_dataset(rows)

    for ds in DATASETS:
        if ds not in grouped:
            continue
        metric = ""
        for k, r in grouped[ds]["retrieve"].items():
            metric = r.get("metric", "")
            break
        plot_one(ds, grouped[ds], out_dir, METRIC_LABEL.get(metric, metric or "Score"))
    plot_combined(grouped, out_dir)
    plot_spectrum(grouped, out_dir, args.spectrum_k)

    figures = sorted(p.name for p in out_dir.glob("*.png"))
    print(f"Wrote {len(figures)} figures to {out_dir}:")
    for f in figures:
        print("  ", f)


if __name__ == "__main__":
    main()
