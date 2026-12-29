#!/usr/bin/env python3
"""W3: zero-shot vs retrieval-augmented MICL, with a k ablation.

Two modes only (no random):
    - none     : zero-shot, no demos (k=0 reference line)
    - retrieve : top-k CLIP-retrieved demos as in-context examples

Retrieval policy is per dataset (see src/retriever.py):
    - cifar100 / flickr30k : image-only CLIP cosine
    - scienceqa / vqav2    : 0.5 image + 0.5 text cosine

Every dataset runs k in {1,2,4,8}. Scoring reuses the W2 task-aware metrics
(src/metrics.py): exact-match / class-token recall / CIDEr. The same fixed-seed
query set is shared across modes and k values for comparability.

The demo index is built ONCE at k=max(ks); smaller k values are truncations of
the same ranking (mathematically identical, avoids re-encoding).

Usage:
    python scripts/eval_k_ablation.py \
      --data-root D:/path/to/output/_full_all \
      --checkpoint /path/to/Qwen2.5-VL-7B-Instruct \
      --datasets scienceqa vqav2 flickr30k cifar100 \
      --ks 1 2 4 8 --num-samples 200 --output-dir D:/path/to/results/w3

CPU dry-run (no 7B, no CLIP index; validates scaffolding + scoring + prompts):
    python scripts/eval_k_ablation.py --data-root ... --dry-run --num-samples 10
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cider import build_context_from_rows  # noqa: E402
from src.metrics import score_sample, summarize  # noqa: E402
from src.prompt import build_icl_messages, build_zero_shot_messages  # noqa: E402
from src.retriever import (  # noqa: E402
    DEFAULT_CLIP,
    DEFAULT_TEXT_MODEL,
    Demo,
    DemoRetriever,
)

DATASETS = ["scienceqa", "vqav2", "flickr30k", "cifar100"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="W3 k 消融：none vs retrieve 两模式")
    p.add_argument("--data-root", required=True, help="W1 产物根目录，含 <dataset>/eval.jsonl 等")
    p.add_argument("--checkpoint", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    p.add_argument("--ks", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--num-samples", type=int, default=200, help="每数据集查询数；0=全部")
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-demos", type=int, default=20000, help="demo 池上限（VQAv2 用）")
    p.add_argument("--clip-model", default=DEFAULT_CLIP, help="CLIP 模型路径或 HF repo id")
    p.add_argument("--text-model", default=DEFAULT_TEXT_MODEL, help="sentence-transformers 句向量模型（默认启用，分数级融合）；传空字符串 '' 回退到 CLIP 文本塔（旧 W3 特征级融合）")
    p.add_argument("--image-weight", type=float, default=None, help="显式覆盖图像权重（默认 0.7 = 0.7 图 + 0.3 文）；传 0.5 复现旧 W3 策略")
    p.add_argument("--device", default=None, help="CLIP / 句向量设备，如 cpu / cuda；默认自动")
    p.add_argument("--output-dir", default=str(ROOT / "results" / "w3_k_ablation"))
    p.add_argument("--dry-run", action="store_true", help="不加载 7B/CLIP，用标准答案当预测验证链路")
    p.add_argument("--skip-none", action="store_true", help="复用已有 none 结果，不重跑零样本")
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


def load_vlm(checkpoint: str, *, device_map: Any = "auto") -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint, quantization_config=bnb, device_map=device_map, trust_remote_code=True
    ).eval()
    processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True)
    return model, processor


def generate_one(
    model: Any, processor: Any, messages: list[dict[str, Any]], max_new_tokens: int
) -> str:
    import torch
    from qwen_vl_utils import process_vision_info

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


def run_mode(
    ds: str,
    mode: str,
    k: int,
    queries: list[dict[str, Any]],
    demos: list[dict[str, Any]],
    retriever: DemoRetriever | None,
    model: Any,
    processor: Any,
    cider_ctx: Any,
    args: argparse.Namespace,
    log: logging.Logger,
) -> dict[str, Any]:
    """Run one (dataset, mode, k) cell. Returns summary dict."""
    results: list[dict[str, Any]] = []
    for i, rec in enumerate(queries):
        if mode == "none":
            msgs = build_zero_shot_messages(rec, ds)
        else:
            # Retrieve top-k (index built at max k; truncate to k).
            d_objs, _scores = retriever.retrieve(
                rec["image_abs"], str(rec.get("question", "")), top_k=k
            )
            # Demo dataclass -> dict expected by build_icl_messages / scoring.
            d_rows = [
                {
                    "image_abs": d.image_path,
                    "question": d.question,
                    "answer": d.answer,
                    "id": (d.meta or {}).get("id"),
                }
                for d in d_objs
            ]
            msgs = build_icl_messages(rec, d_rows, ds)

        if args.dry_run:
            pred = str(rec.get("answer", ""))
        else:
            pred = generate_one(model, processor, msgs, args.max_new_tokens)

        scored = score_sample(rec, pred, ds, cider_ctx)
        scored.update(id=rec.get("id"), mode=mode, k=k)
        if mode == "retrieve":
            scored["demo_ids"] = [d.get("id") for d in d_rows]
            scored["n_images_in"] = len(d_rows) + 1
        results.append(scored)
        if (i + 1) % 20 == 0:
            log.info("  [%s %s k=%d] %d/%d", ds, mode, k, i + 1, len(queries))

    summary = summarize(results, mode, ds, k)
    summary["dry_run"] = args.dry_run
    summary["seed"] = args.seed
    summary["num_samples_arg"] = args.num_samples
    if mode == "retrieve" and retriever is not None:
        summary["image_weight"] = retriever.image_weight
        summary["text_model"] = retriever.text_model_name
    return summary


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("eval_k_ablation")

    data_root = Path(args.data_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ks = sorted(set(int(k) for k in args.ks))
    max_k = max(ks)

    model = processor = None
    if not args.dry_run:
        log.info("Loading 7B model (4bit NF4): %s", args.checkpoint)
        model, processor = load_vlm(args.checkpoint)
        log.info("Model loaded.")

    # table[ds][mode][k] = summary
    table: dict[str, dict[str, dict[int, dict[str, Any]]]] = {}

    for ds in args.datasets:
        ds_dir = data_root / ds
        eval_path = ds_dir / "eval.jsonl"
        demos_path = ds_dir / "demos.jsonl"
        for p in (eval_path, demos_path):
            if not p.exists():
                log.error("[%s] missing %s; skip", ds, p)
                break
        else:
            log.info("========== %s ==========", ds)
            query_rows = read_jsonl(eval_path)
            resolve_images(query_rows, ds_dir)
            query_rows = sample_queries(query_rows, args.num_samples, args.seed)

            demo_rows = read_jsonl(demos_path)
            resolve_images(demo_rows, ds_dir)
            log.info("[%s] queries=%d demos=%d seed=%d", ds, len(query_rows), len(demo_rows), args.seed)

            cider_ctx = build_context_from_rows(query_rows) if ds == "flickr30k" else None
            table[ds] = {"none": {}, "retrieve": {}}

            # ---- Build demo index once at max_k (per-dataset weight policy) ----
            # Needed by retrieve at every k; in dry-run it is sequential-only
            # (no CLIP load).
            retriever = DemoRetriever(
                dataset=ds,
                top_k=max_k,
                clip_model=args.clip_model,
                cache_dir=str(out_dir / "_cache" / "retriever"),
                device=args.device,
                max_demos=args.max_demos,
                text_model_name=args.text_model,
                image_weight=args.image_weight,
                logger=log,
            )
            demo_objs = [
                Demo(
                    image_path=d["image_abs"],
                    question=str(d.get("question", "")),
                    answer=str(d.get("answer", "")),
                    meta={"id": d.get("id")},
                )
                for d in demo_rows
            ]
            retriever.build_index(
                demo_objs, use_cache=not args.dry_run, sequential_only=args.dry_run
            )
            log.info(
                "[%s] retriever image_weight=%.2f text_model=%s degraded=%s",
                ds, retriever.image_weight, args.text_model or "clip-text", retriever.degraded,
            )

            # ---- none (k=0) ----
            none_summary: dict[str, Any] | None = None
            none_path = out_dir / f"{ds}_none.json"
            if args.skip_none and none_path.exists():
                none_summary = json.loads(none_path.read_text(encoding="utf-8"))
                log.info("[%s] reuse none result from %s", ds, none_path.name)
            else:
                none_summary = run_mode(
                    ds, "none", 0, query_rows, [], None, model, processor, cider_ctx, args, log
                )
                none_path.write_text(
                    json.dumps(none_summary, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            table[ds]["none"][0] = none_summary

            # ---- retrieve at each k ----
            for k in ks:
                summary = run_mode(
                    ds, "retrieve", k, query_rows, demo_rows, retriever,
                    model, processor, cider_ctx, args, log,
                )
                (out_dir / f"{ds}_retrieve_k{k}.json").write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                table[ds]["retrieve"][k] = summary
                log.info(
                    "DONE %s retrieve k=%d metric=%s score=%.4f -> %s",
                    ds, k, summary["metric"], summary["mean_score"], f"{ds}_retrieve_k{k}.json",
                )

    # ---- Flatten table for plotting ----
    flat: list[dict[str, Any]] = []
    for ds, modes in table.items():
        none_s = modes["none"].get(0, {})
        base_score = none_s.get("mean_score", 0.0)
        base_acc = none_s.get("accuracy")
        flat.append({
            "dataset": ds, "mode": "none", "k": 0,
            "metric": none_s.get("metric", ""),
            "metric_kind": none_s.get("metric_kind", ""),
            "score": base_score, "accuracy": base_acc, "correct": none_s.get("correct"),
            "num_samples": none_s.get("num_samples", 0),
        })
        for k in sorted(modes["retrieve"]):
            s = modes["retrieve"][k]
            flat.append({
                "dataset": ds, "mode": "retrieve", "k": k,
                "metric": s.get("metric", ""),
                "metric_kind": s.get("metric_kind", ""),
                "score": s.get("mean_score", 0.0), "accuracy": s.get("accuracy"),
                "correct": s.get("correct"), "num_samples": s.get("num_samples", 0),
                "delta": round(s.get("mean_score", 0.0) - base_score, 4),
                "image_weight": s.get("image_weight"),
                "text_model": s.get("text_model"),
            })

    (out_dir / "ablation_table.json").write_text(
        json.dumps(flat, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_table_md(flat, out_dir / "ablation_table.md")
    log.info("All done. Table: %s", out_dir / "ablation_table.md")


def write_table_md(flat: list[dict[str, Any]], path: Path) -> None:
    md = [
        "# W3 k-ablation: none vs retrieve",
        "",
        "Score = accuracy for binary metrics (scienceqa/vqav2/cifar100) and mean "
        "CIDEr for flickr30k. Delta = retrieve - none (k=0).",
        "",
        "| Dataset | Metric | k | Score | Delta | Correct/N |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in flat:
        correct_cell = (
            f"{r['correct']}/{r['num_samples']}"
            if r["metric_kind"] == "binary" and r["correct"] is not None
            else "\u2014"
        )
        delta_cell = f"{r['delta']:+.4f}" if "delta" in r else "reference"
        md.append(
            f"| {r['dataset']} | {r['metric']} | {r['k']} | {r['score']:.4f} | "
            f"{delta_cell} | {correct_cell} |"
        )
    path.write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
