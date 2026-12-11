#!/usr/bin/env python3
"""Zero-shot baseline evaluation across four multimodal benchmarks.

Scope (deliberately minimal for the first evaluation milestone):
    - Evaluation framework only: unified data loading, task-aware scoring,
      fixed-seed sampling, JSONL/JSON outputs.
    - ONE inference mode: zero-shot (no in-context demos, no retrieval).
    - Four datasets: scienceqa / vqav2 / flickr30k / cifar100.

The model is loaded once (4-bit NF4 on GPU) and reused for all datasets.
Flickr30k uses CLIP image-text similarity (not exact-match); all other
datasets use task-aware normalized exact-match / class-token recall.

Expected W1 data layout:
    <data-root>/<dataset>/{eval.jsonl,demos.jsonl,images/}

Usage:
    python scripts/eval_zero_shot.py \
      --data-root D:/path/to/output \
      --checkpoint /path/to/Qwen2.5-VL-7B-Instruct \
      --datasets scienceqa vqav2 flickr30k cifar100 \
      --num-samples 60 --output-dir D:/path/to/results

Smoke test (no model load, validates data/scoring plumbing):
    python scripts/eval_zero_shot.py --data-root ... --dry-run --num-samples 10
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.clip_scorer import DEFAULT_CLIP_LOCAL, CLIPScorer  # noqa: E402
from src.metrics import score_sample, summarize  # noqa: E402
from src.prompt import build_zero_shot_messages  # noqa: E402

DATASETS = ["scienceqa", "vqav2", "flickr30k", "cifar100"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="零样本四数据集评测框架（W2）")
    p.add_argument("--data-root", required=True, help="W1 产物根目录，含 <dataset>/eval.jsonl 等")
    p.add_argument(
        "--checkpoint",
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        help="Qwen2.5-VL-7B 权重路径（本地目录或 HF repo id）",
    )
    p.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    p.add_argument(
        "--num-samples", type=int, default=60, help="每数据集查询数（固定 seed 抽样）；0 表示全部"
    )
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default=str(ROOT / "results" / "zero_shot"))
    p.add_argument("--clip-model", default=DEFAULT_CLIP_LOCAL, help="CLIP 权重路径（Flickr30k 评分用）")
    p.add_argument(
        "--dry-run", action="store_true", help="不加载 7B，用标准答案当预测验证数据/评分链路"
    )
    return p.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def resolve_images(rows: list[dict[str, Any]], ds_dir: Path) -> None:
    for r in rows:
        p = Path(r["image_path"])
        if not p.is_absolute():
            p = ds_dir / p
        r["image_abs"] = str(p)


def sample_queries(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    if n <= 0 or n >= len(rows):
        return rows
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(rows)), n))
    return [rows[i] for i in idx]


def load_model(checkpoint: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint, quantization_config=bnb, device_map="auto", trust_remote_code=True
    ).eval()
    processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True)
    return model, processor


def generate_one(
    model: Any, processor: Any, record: dict[str, Any], max_new_tokens: int, dataset: str = ""
) -> str:
    import torch
    from qwen_vl_utils import process_vision_info

    messages = build_zero_shot_messages(record, dataset)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    batch = processor(text=[text], images=image_inputs, padding=True, return_tensors="pt")
    if video_inputs:
        batch["videos"] = video_inputs
    batch = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in batch.items()}
    with torch.no_grad():
        out = model.generate(
            **batch, max_new_tokens=max_new_tokens, min_new_tokens=1, do_sample=False
        )
    return processor.batch_decode(
        out[:, batch["input_ids"].shape[1] :], skip_special_tokens=True
    )[0]


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("eval_zero_shot")

    data_root = Path(args.data_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = processor = None
    if not args.dry_run:
        log.info("Loading 7B model (4bit NF4): %s", args.checkpoint)
        model, processor = load_model(args.checkpoint)
        log.info("Model loaded.")

    # CLIP scorer only needed for Flickr30k caption scoring.
    caption_fn: Callable[[str, str], float | None] | None = None
    if "flickr30k" in args.datasets:
        scorer = CLIPScorer(model_name=args.clip_model, logger=log)
        if scorer.load():
            caption_fn = scorer.similarity

    all_summaries: list[dict[str, Any]] = []
    for ds in args.datasets:
        ds_dir = data_root / ds
        eval_path = ds_dir / "eval.jsonl"
        if not eval_path.exists():
            log.error("[%s] missing %s; skip", ds, eval_path)
            continue
        query_rows = read_jsonl(eval_path)
        resolve_images(query_rows, ds_dir)
        query_rows = sample_queries(query_rows, args.num_samples, args.seed)
        log.info("=== %s: queries=%d (seed=%d) ===", ds, len(query_rows), args.seed)

        results: list[dict[str, Any]] = []
        for i, rec in enumerate(query_rows):
            pred = str(rec.get("answer", "")) if args.dry_run else generate_one(
                model, processor, rec, args.max_new_tokens, ds
            )
            scored = score_sample(rec, pred, ds, caption_fn)
            scored.update(id=rec.get("id"))
            results.append(scored)
            if (i + 1) % 10 == 0:
                log.info("  %s %d/%d", ds, i + 1, len(query_rows))

        summary = summarize(results, "zero_shot", ds, 0)
        summary["dry_run"] = args.dry_run
        summary["checkpoint"] = args.checkpoint
        summary["seed"] = args.seed
        summary["num_samples_arg"] = args.num_samples
        out_path = out_dir / f"zero_shot_{ds}.json"
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        all_summaries.append(summary)
        log.info(
            "DONE %s metric=%s acc=%.4f correct=%d/%d empty=%d -> %s",
            ds,
            summary["metric"],
            summary["accuracy"],
            summary["correct"],
            summary["num_samples"],
            summary["empty_predictions"],
            out_path.name,
        )

    # Aggregate baseline table (JSON + Markdown).
    table = [
        {
            "dataset": s["dataset"],
            "metric": s["metric"],
            "accuracy": s["accuracy"],
            "correct": s["correct"],
            "num_samples": s["num_samples"],
            "empty_predictions": s["empty_predictions"],
        }
        for s in all_summaries
    ]
    (out_dir / "baseline_table.json").write_text(
        json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = [
        "# Zero-shot baseline (four datasets)",
        "",
        "| Dataset | Metric | Accuracy | Correct / N | Empty preds |",
        "|---|---|---:|---:|---:|",
    ]
    for r in table:
        md.append(
            f"| {r['dataset']} | {r['metric']} | {r['accuracy']:.4f} | "
            f"{r['correct']}/{r['num_samples']} | {r['empty_predictions']} |"
        )
    (out_dir / "baseline_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log.info("All done. Baseline table: %s", out_dir / "baseline_table.md")


if __name__ == "__main__":
    main()
