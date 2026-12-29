#!/usr/bin/env python3
"""Keep correct, nonempty ActICL trajectories from the frozen SFT source."""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_acticl_data import load_prepared  # noqa: E402
from scripts.eval_acticl_baselines import CHECKPOINT  # noqa: E402
from src.acticl.bank import BANK_FILE, BANK_METADATA, file_hash, read_jsonl, write_jsonl  # noqa: E402
from src.acticl.sft import accepted_answer, sft_signature, sft_targets  # noqa: E402
from src.cider import build_context_from_rows  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, required=True, nargs="+")
    parser.add_argument("--out", type=Path, default=ROOT / "data/acticl/sft.jsonl")
    parser.add_argument("--acticl-dir", type=Path, default=ROOT / "data/acticl")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--acquisition-budget", type=int, default=8192)
    parser.add_argument("--target-pairs", type=int)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.target_pairs is not None and args.target_pairs < 1:
        parser.error("--target-pairs must be positive")

    from transformers import AutoProcessor
    tokenizer = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True).tokenizer
    rows, _, _ = load_prepared(args.acticl_dir)
    source = {row["id"]: row for row in rows if row["split"] == "sft_source"}
    cider_context = build_context_from_rows([q for q in source.values() if q["dataset"] == "flickr30k"])
    bank_hash = file_hash(args.acticl_dir / BANK_FILE)
    sources_hash = file_hash(args.acticl_dir / "sources.json")
    metadata = json.loads((args.acticl_dir / BANK_METADATA).read_text(encoding="utf-8"))
    if bank_hash != metadata["banks_sha256"] or sources_hash != metadata["sources_sha256"]:
        raise ValueError("Frozen manifest checksum mismatch")
    attempted = [row for path in args.rollouts for row in read_jsonl(path)]
    ids = {r["query_id"] for r in attempted}
    if ids - source.keys():
        raise ValueError("SFT inputs contain queries outside the frozen SFT source")
    banks = {row["query_id"]: row["demo_ids"] for row in read_jsonl(args.acticl_dir / BANK_FILE)
             if row["query_id"] in ids}
    stats: dict[str, Counter] = {}
    known = set()
    accepted = []
    for r in attempted:
        dataset = r["dataset"]
        counts = stats.setdefault(dataset, Counter())
        counts["attempts"] += 1
        query = source[r["query_id"]]
        bank = banks[query["id"]]
        if (
            r["split"] != "sft_source" or dataset != query["dataset"]
            or r["sources_sha256"] != sources_hash or r["banks_sha256"] != bank_hash
            or r["checkpoint"] != args.checkpoint or set(r["preview_demo_ids"]) - set(bank)
        ):
            raise ValueError("A rollout does not match the frozen source, bank, or checkpoint")
        if r["budgets"]["acquisition"] != args.acquisition_budget:
            counts["different_budget"] += 1
            continue
        answer = accepted_answer(r, query, cider_context)
        if answer is None:
            counts["discarded_by_outcome"] += 1
            continue
        targets = sft_targets(r, answer, tokenizer, args.max_length)
        if targets is None:
            counts["too_long"] += 1
            continue
        signature = sft_signature(r, targets)
        if signature in known:
            counts["duplicate"] += 1
            continue
        known.add(signature)
        counts["accepted"] += 1
        pair = {
            "id": f"sft_{len(accepted):05d}_{query['id']}", "query_id": query["id"],
            "dataset": dataset, "query": {"question": query["question"], "image_path": query["image_key"]},
            "bank_ids": bank, "requested": r["requested"], "steps": r["steps"],
            "preview_demo_ids": r["preview_demo_ids"], "context_demo_ids": r["context_demo_ids"],
            "budgets": r["budgets"], "finish_reason": r["finish_reason"],
            "answering_tokens": r["answering_tokens"], "reward": r["reward"],
            "tokens_acq": r["tokens_acq"], "tokens_ctx": r["tokens_ctx"],
            "trajectory_messages": [{"role": "assistant", "content": target} for _, target in targets[:-1]],
            "answer_message": {"role": "assistant", "content": answer["pred_raw"]},
            "task_score": answer["score"], "policy": r["policy"], "checkpoint": r["checkpoint"],
            "sources_sha256": sources_hash, "banks_sha256": bank_hash,
        }
        if r.get("adapter"):
            pair["collection_adapter"] = r["adapter"]
        accepted.append(pair)
    if not accepted:
        raise ValueError(f"No rollout passed filtering: {stats}")
    eligible = len(accepted)
    if args.target_pairs is not None:
        if eligible < args.target_pairs:
            raise ValueError(f"Only {eligible} distinct pairs passed filtering; target is {args.target_pairs}")
        by_query = defaultdict(list)
        for pair in accepted:
            by_query[pair["query_id"]].append(pair)
        groups = list(by_query.values())
        random.Random(args.seed).shuffle(groups)
        for group in groups:
            group.sort(key=lambda pair: (-pair["task_score"], -pair["reward"]))
        # Choose one pair per query before selecting a second pair from any query.
        accepted = [pair for level in range(max(map(len, groups))) for group in groups
                    for pair in group[level:level + 1]][:args.target_pairs]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        staged = Path(tmp) / args.out.name
        write_jsonl(staged, accepted)
        staged.replace(args.out)
    report = {
        "attempts": len(attempted), "accepted": len(accepted),
        "eligible_before_target": eligible,
        "selected_by_dataset": Counter(row["dataset"] for row in accepted),
        "selected_by_policy": Counter(row["policy"] for row in accepted),
        "unique_queries": len({row["query_id"] for row in accepted}), "by_dataset": stats,
        "max_length": args.max_length, "acquisition_budget": args.acquisition_budget,
        "rollouts_sha256": {str(path): file_hash(path) for path in args.rollouts},
    }
    args.out.with_suffix(".summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
