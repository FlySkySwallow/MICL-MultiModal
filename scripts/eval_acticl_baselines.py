#!/usr/bin/env python3
"""Evaluate zero-shot, random 4-shot, and CLIP 4-shot on frozen ActICL queries."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_k_ablation import generate_one, load_vlm  # noqa: E402
from src.acticl.bank import (  # noqa: E402
    BANK_FILE, BANK_METADATA, FIXED_SHOTS, QUERY_QUOTAS, Row, file_hash, read_jsonl, rng_for,
)
from src.cider import build_context_from_rows  # noqa: E402
from src.metrics import score_sample, summarize  # noqa: E402
from src.prompt import build_icl_messages, build_zero_shot_messages  # noqa: E402

LOG = logging.getLogger("eval_acticl_baselines")
MODES = ("none", "random", "retrieve")
CHECKPOINT = ROOT / "data/hf_cache/Qwen2.5-VL-7B-Instruct"


def generate_batch(model, processor, messages: list[list[dict]], max_new_tokens: int) -> list[str]:
    if len(messages) == 1:
        return [generate_one(model, processor, messages[0], max_new_tokens)]

    import torch
    from qwen_vl_utils import process_vision_info

    texts = [processor.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=True
    ) for conversation in messages]
    images, _ = process_vision_info(messages)
    inputs = processor(
        text=texts, images=images, padding=True, padding_side="left", return_tensors="pt"
    ).to(model.device)
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, min_new_tokens=1, do_sample=False
        )
    return processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def predict(model, processor, messages: list[list[dict]], max_new_tokens: int) -> list[str]:
    import torch

    try:
        return generate_batch(model, processor, messages, max_new_tokens)
    except torch.OutOfMemoryError:
        if len(messages) == 1:
            raise
    # Retry outside the exception handler so its traceback releases the batch tensors.
    torch.cuda.empty_cache()
    middle = len(messages) // 2
    return (
        predict(model, processor, messages[:middle], max_new_tokens)
        + predict(model, processor, messages[middle:], max_new_tokens)
    )


def evaluate(
    queries: list[Row], pool: dict[str, Row], banks: dict[str, Row],
    dataset: str, mode: str, cider_context, model, processor, args: argparse.Namespace,
) -> dict:
    results = []
    for start in range(0, len(queries), args.batch_size):
        batch = queries[start:start + args.batch_size]
        messages, demo_lists = [], []
        for query in batch:
            demo_ids = []
            if mode == "none":
                message = build_zero_shot_messages(query, dataset)
            else:
                bank = banks[query["id"]]
                if mode == "random":
                    generator = rng_for(args.seed, query["id"])
                    demo_ids = generator.sample(bank["demo_ids"], FIXED_SHOTS)
                else:
                    demo_ids = bank["retrieve_demo_ids"]
                if len(set(demo_ids)) != FIXED_SHOTS or not set(demo_ids).issubset(bank["demo_ids"]):
                    raise ValueError(f"Invalid {mode} demos for {query['id']}")
                message = build_icl_messages(query, [pool[demo_id] for demo_id in demo_ids], dataset)
            messages.append(message)
            demo_lists.append(demo_ids)
        if args.dry_run:
            predictions = [str(query["answer"]) for query in batch]
        else:
            predictions = predict(model, processor, messages, args.max_new_tokens)
        for query, pred, demo_ids in zip(batch, predictions, demo_lists, strict=True):
            scored = score_sample(query, pred, dataset, cider_context)
            scored.update(id=query["id"], demo_ids=demo_ids, n_images_in=len(demo_ids) + 1)
            results.append(scored)
        if len(results) == len(queries) or len(results) // 50 > start // 50:
            LOG.info("%s %s: %d/%d", dataset, mode, len(results), len(queries))
    return summarize(results, mode, dataset, 0 if mode == "none" else FIXED_SHOTS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "output")
    parser.add_argument("--acticl-dir", type=Path, default=ROOT / "data/acticl")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    parser.add_argument("--datasets", nargs="+", choices=tuple(QUERY_QUOTAS), default=list(QUERY_QUOTAS))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--num-samples", type=int, default=0, help="Limit per dataset; 0 uses the entire split")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Reuse completed dataset/mode cells with the same inputs")
    parser.add_argument("--seed", type=int, default=2026, help="Random baseline demo seed")
    parser.add_argument("--dry-run", action="store_true", help="Validate prompts and metrics with gold answers")
    args = parser.parse_args()
    if args.num_samples < 0 or args.max_new_tokens < 1:
        parser.error("--num-samples must be nonnegative and --max-new-tokens must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    sources_path = args.acticl_dir / "sources.json"
    sources = json.loads(sources_path.read_text(encoding="utf-8"))
    held_out_path = args.acticl_dir / "held_out.jsonl"
    if file_hash(held_out_path) != sources["files_sha256"][held_out_path.name]:
        raise ValueError("Frozen held-out manifest changed")
    out = args.output_dir or ROOT / "results/acticl" / ("baseline_dry_run" if args.dry_run else "baselines")
    out.mkdir(parents=True, exist_ok=True)

    rows = list(read_jsonl(held_out_path))
    full_queries = {ds: [row for row in rows if row["dataset"] == ds] for ds in args.datasets}
    selected = {
        ds: queries[:args.num_samples] if args.num_samples else queries
        for ds, queries in full_queries.items()
    }
    query_ids = {query["id"] for queries in selected.values() for query in queries}
    pool, banks = {}, {}
    metadata = None
    if set(args.modes) - {"none"}:
        metadata = json.loads((args.acticl_dir / BANK_METADATA).read_text(encoding="utf-8"))
        if metadata["sources_sha256"] != file_hash(sources_path):
            raise ValueError("Banks and held-out manifest are out of sync")
        bank_path = args.acticl_dir / BANK_FILE
        pool_path = args.acticl_dir / "demo_pool.jsonl"
        if file_hash(bank_path) != metadata["banks_sha256"]:
            raise ValueError("Frozen banks file changed")
        if file_hash(pool_path) != sources["files_sha256"][pool_path.name]:
            raise ValueError("Frozen demo pool changed")
        banks = {row["query_id"]: row for row in read_jsonl(bank_path) if row["query_id"] in query_ids}
        if banks.keys() != query_ids:
            raise ValueError("One or more held-out queries have no bank")
        required_ids = {demo_id for row in banks.values() for demo_id in row["demo_ids"]}
        pool = {row["id"]: row for row in read_jsonl(pool_path) if row["id"] in required_ids}
        if pool.keys() != required_ids:
            raise ValueError("Candidate bank references an unknown demo")

    for row in [query for queries in selected.values() for query in queries] + list(pool.values()):
        image = (args.data_root / row["image_key"]).resolve()
        if not image.is_file():
            raise FileNotFoundError(image)
        row["image_abs"] = str(image)

    model = processor = None
    provenance = {
        "dry_run": args.dry_run,
        "smoke_data": sources["smoke"],
        "sources_sha256": file_hash(sources_path),
        "banks_sha256": metadata["banks_sha256"] if metadata else None,
        "checkpoint": args.checkpoint,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "random_seed": args.seed,
    }
    table = []
    for ds, queries in selected.items():
        # Keep Flickr30k IDF fixed even when testing a small evaluation subset.
        cider_context = build_context_from_rows(full_queries[ds]) if ds == "flickr30k" else None
        for mode in args.modes:
            k = 0 if mode == "none" else FIXED_SHOTS
            path = out / f"{ds}_{mode}_k{k}.json"
            with FileLock(str(path) + ".lock"):
                result = None
                if args.resume and path.is_file():
                    previous = json.loads(path.read_text(encoding="utf-8"))
                    if (
                        all(previous.get(key) == value for key, value in provenance.items())
                        and [row["id"] for row in previous["per_sample"]] == [row["id"] for row in queries]
                    ):
                        result = previous
                        LOG.info("Reusing %s", path)
                if result is None:
                    if not args.dry_run and model is None:
                        model, processor = load_vlm(args.checkpoint)
                    result = evaluate(queries, pool, banks, ds, mode, cider_context, model, processor, args)
                    result.update(provenance)
                    staged = path.with_suffix(".tmp")
                    staged.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    staged.replace(path)
            table.append({key: value for key, value in result.items() if key != "per_sample"})
    staged_table = out / f".baseline_table.{os.getpid()}.tmp"
    staged_table.write_text(
        json.dumps(table, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    staged_table.replace(out / "baseline_table.json")
    LOG.info("Results written to %s", out)


if __name__ == "__main__":
    main()
