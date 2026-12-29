#!/usr/bin/env python3
"""Exercise ActICL acquisition, fresh answering, and scoring on frozen banks."""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import tempfile
from pathlib import Path
from itertools import islice

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_acticl_data import CLIP_PATH, load_prepared  # noqa: E402
from scripts.eval_acticl_baselines import CHECKPOINT  # noqa: E402
from scripts.eval_k_ablation import load_vlm  # noqa: E402
from src.acticl.actions import Budgets  # noqa: E402
from src.acticl.bank import (  # noqa: E402
    BANK_FILE, BANK_METADATA, QUERY_QUOTAS, SPLITS, file_hash, read_jsonl, write_jsonl,
)
from src.acticl.rollout import QwenBackend, RolloutJob, rollout, rollout_model_batch  # noqa: E402
from src.acticl.sft import accepted_answer, sft_signature, sft_targets  # noqa: E402
from src.acticl.similarity import ClipSimilarity, GoalSearch, clip_fingerprint  # noqa: E402
from src.cider import build_context_from_rows  # noqa: E402

LOG = logging.getLogger("run_acticl_rollout")


def parse_count(value: str) -> int | None:
    if value == "adaptive":
        return None
    if not value.isascii() or not value.isdecimal():
        raise argparse.ArgumentTypeError("Use a nonnegative count or 'adaptive'")
    return int(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "output")
    parser.add_argument("--acticl-dir", type=Path, default=ROOT / "data/acticl")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/acticl_cache")
    parser.add_argument("--clip-model", type=Path, default=CLIP_PATH)
    parser.add_argument("--clip-device", default="cpu")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    parser.add_argument("--split", choices=SPLITS, default="sft_source")
    parser.add_argument("--datasets", nargs="+", choices=tuple(QUERY_QUOTAS), default=list(QUERY_QUOTAS))
    parser.add_argument("--per-dataset", type=int, default=1)
    parser.add_argument("--query-offset", type=int, default=0,
                        help="Skip this many frozen queries per dataset before selecting the rollout sample")
    parser.add_argument("--shots", nargs="+", type=parse_count, default=[4, None])
    parser.add_argument("--acquisition-budget", type=int, default=Budgets.acquisition,
                        help="Cumulative acquisition tokens; default uses the local Micro tier")
    parser.add_argument("--trajectories", type=int, default=1)
    parser.add_argument("--answer-samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--alternate-shots", action="store_true",
                        help="Assign one of the requested shot counts to each query in turn")
    parser.add_argument("--resume", action="store_true", help="Reuse completed batches from this output")
    parser.add_argument("--accepted-target", type=int,
                        help="Stop after this many distinct eligible SFT pairs in this shard")
    parser.add_argument("--sft-max-length", type=int, default=4096)
    parser.add_argument("--policy", choices=("scripted", "model"), default="model")
    parser.add_argument("--dry-run", action="store_true", help="Use scripted tool calls and score the gold answer")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.per_dataset, args.acquisition_budget, args.trajectories, args.answer_samples,
           args.batch_size, args.num_shards) < 1:
        parser.error("Counts and budgets must be positive")
    if args.query_offset < 0:
        parser.error("--query-offset must be nonnegative")
    if not 0.0 <= args.temperature <= 2.0:
        parser.error("--temperature must be between 0 and 2")
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must be between zero and --num-shards minus one")
    if args.batch_size > 1 and (args.dry_run or args.policy != "model"):
        parser.error("Batched rollout requires real model inference")
    if args.resume and args.batch_size == 1:
        parser.error("--resume requires --batch-size above one")
    if args.accepted_target is not None and (
        args.accepted_target < 1 or args.sft_max_length < 1 or args.batch_size == 1 or args.split != "sft_source"
    ):
        parser.error("--accepted-target requires positive counts and batched SFT source rollouts")
    if args.dry_run and args.adapter:
        parser.error("--adapter requires real model inference")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    policy = "scripted" if args.dry_run else args.policy
    output = args.output or ROOT / "results/acticl/rollout" / (
        "dry_run.jsonl" if args.dry_run else f"{policy}.jsonl"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.batch_size > 1:
        with FileLock(str(output) + ".lock"):
            run_rollouts(args, policy, output)
    else:
        run_rollouts(args, policy, output)


def run_rollouts(args: argparse.Namespace, policy: str, output: Path) -> None:
    queries, pool, _ = load_prepared(args.acticl_dir)
    metadata = json.loads((args.acticl_dir / BANK_METADATA).read_text(encoding="utf-8"))
    sources_sha = file_hash(args.acticl_dir / "sources.json")
    if sources_sha != metadata["sources_sha256"]:
        raise ValueError("Banks and query manifest are out of sync")
    path = args.acticl_dir / BANK_FILE
    if file_hash(path) != metadata["banks_sha256"]:
        raise ValueError("Frozen banks file changed")
    selected = []
    for dataset in args.datasets:
        dataset_queries = [q for q in queries if q["split"] == args.split and q["dataset"] == dataset]
        sample = dataset_queries[args.query_offset:args.query_offset + args.per_dataset]
        if not sample:
            parser.error(f"No queries remain for {dataset} after --query-offset in {args.split}")
        selected.extend(
            (query, [args.shots[i % len(args.shots)]] if args.alternate_shots else args.shots)
            for i, query in enumerate(sample) if i % args.num_shards == args.shard_index
        )
    if args.accepted_target:
        step = max(1, args.batch_size // args.trajectories)
        blocks = [selected[start:start + step] for start in range(0, len(selected), step)]
        random.Random(args.seed).shuffle(blocks)
        selected = [item for block in blocks for item in block]
    ids = {row["id"] for row, _ in selected}
    if not ids:
        parser.error("The selected shard is empty")
    banks = {row["query_id"]: row["demo_ids"] for row in read_jsonl(path) if row["query_id"] in ids}
    if banks.keys() != ids:
        raise ValueError("Selected queries are missing frozen banks")
    by_id = {row["id"]: row for row in pool}
    for row in [q for q, _ in selected] + [by_id[i] for i in {i for bank in banks.values() for i in bank}]:
        row["image_abs"] = str((args.data_root / row["image_key"]).resolve())

    model_hashes = clip_fingerprint(args.clip_model)
    if model_hashes != metadata["clip_model_sha256"]:
        raise ValueError("CLIP weights or preprocessing differ from the frozen feature cache")
    encoder = ClipSimilarity(args.clip_model, args.data_root, args.cache_dir, model_hashes, args.clip_device, 64)
    index = GoalSearch(encoder, queries + pool)

    if args.dry_run:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
        model = None
    else:
        import torch
        torch.manual_seed(args.seed)
        model, processor = load_vlm(args.checkpoint)
        if args.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, args.adapter).eval()
    backend = QwenBackend(processor, model)
    cider_context = (
        build_context_from_rows([q for q in queries if q["split"] == args.split and q["dataset"] == "flickr30k"])
        if "flickr30k" in args.datasets else None
    )
    budgets = Budgets(acquisition=args.acquisition_budget)
    provenance = {
        "split": args.split, "checkpoint": args.checkpoint,
        "adapter": str(args.adapter) if args.adapter else None,
        "sources_sha256": sources_sha, "banks_sha256": metadata["banks_sha256"],
    }

    def jobs():
        for query, requests in selected:
            bank = [by_id[i] for i in banks[query["id"]]]
            search = index.for_bank(bank)
            for requested in requests:
                for variant in range(args.trajectories):
                    yield RolloutJob(query, bank, requested, search, variant)

    if args.batch_size > 1:
        parts = output.with_suffix(output.suffix + ".parts")
        signature = {
            **provenance, "budget": args.acquisition_budget, "seed": args.seed,
            "adapter_sha256": file_hash(args.adapter / "adapter_model.safetensors") if args.adapter else None,
            "selection": [[row["id"], shots] for row, shots in selected],
            "batch_size": args.batch_size, "trajectories": args.trajectories,
            "answer_samples": args.answer_samples, "temperature": args.temperature,
            "accepted_target": args.accepted_target, "sft_max_length": args.sft_max_length,
        }
        manifest = parts / "manifest.json"
        if parts.exists():
            if not args.resume or not manifest.is_file() or json.loads(manifest.read_text()) != signature:
                raise ValueError(f"Existing batch directory does not match this invocation: {parts}")
        else:
            parts.mkdir()
            manifest.write_text(json.dumps(signature, indent=2) + "\n", encoding="utf-8")

        def rows():
            iterator = jobs()
            count = 0
            examples = {q["id"]: q for q, _ in selected}
            accepted = set()
            for batch_index, batch in enumerate(iter(lambda: list(islice(iterator, args.batch_size)), [])):
                path = parts / f"{batch_index:06d}.jsonl"
                if path.is_file():
                    records = list(read_jsonl(path))
                    expected = [(j.query["id"], j.requested, j.variant) for j in batch]
                    if [(r["query_id"], r["requested"], r.get("variant", 0)) for r in records] != expected:
                        raise ValueError(f"Saved batch is inconsistent: {path}")
                else:
                    torch.manual_seed(args.seed + batch_index)
                    records = rollout_model_batch(batch, budgets, backend, cider_context,
                                                  answer_samples=args.answer_samples,
                                                  temperature=args.temperature)
                    for record in records:
                        record.update(provenance)
                    with tempfile.TemporaryDirectory(dir=parts) as tmp:
                        staged = Path(tmp) / path.name
                        write_jsonl(staged, records)
                        staged.rename(path)
                count += len(records)
                if args.accepted_target:
                    for record in records:
                        answer = accepted_answer(record, examples[record["query_id"]], cider_context)
                        if answer is not None:
                            targets = sft_targets(record, answer, processor.tokenizer, args.sft_max_length)
                            if targets is not None:
                                accepted.add(sft_signature(record, targets))
                LOG.info("Batch %d, completed %d trajectories, nonempty %d/%d in batch, eligible %s",
                         batch_index + 1, count, sum(bool(r["context_demo_ids"]) for r in records),
                         len(records), len(accepted) if args.accepted_target else "unfiltered")
                yield from records
                if args.accepted_target and len(accepted) >= args.accepted_target:
                    break

    else:
        def rows():
            for job in jobs():
                record = rollout(
                    job.query, job.bank, job.requested, budgets, backend, job.search, cider_context,
                    policy=policy, dry_run=args.dry_run, variant=job.variant,
                    answer_samples=args.answer_samples, temperature=args.temperature,
                )
                record.update(provenance)
                LOG.info(
                    "%s shots=%s %s demos=%d acquisition=%d reward=%.4f",
                    job.query["id"], job.requested, record["finish_reason"], len(record["context_demo_ids"]),
                    record["tokens_acq"], record["reward"],
                )
                yield record

    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        write_jsonl(staged, rows())
        staged.replace(output)
    LOG.info("Wrote %s", output)


if __name__ == "__main__":
    main()
