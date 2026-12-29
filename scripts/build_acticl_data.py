#!/usr/bin/env python3
"""Freeze the ActICL splits, build CLIP demo banks, and verify both."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.acticl.bank import (  # noqa: E402
    BANK_FILE, BANK_METADATA, BANK_QUOTAS, DEMO_QUOTAS, QUERY_QUOTAS, SPLITS, BankBuilder, check_banks,
    check_split, file_hash, load_rows, read_jsonl, select_pool, split_queries, write_jsonl,
)
from src.acticl.similarity import ClipSimilarity, clip_fingerprint  # noqa: E402
from src.retriever import DEFAULT_IMAGE_WEIGHT  # noqa: E402

LOG = logging.getLogger("build_acticl_data")
CLIP_PATH = (
    ROOT / "data/hf_cache/models--openai--clip-vit-base-patch32/snapshots"
    / "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
)


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare(args: argparse.Namespace) -> None:
    if args.out.exists():
        raise FileExistsError(f"{args.out} already exists. Use --phase banks or choose a new --out.")
    if args.smoke:
        query_quotas = {dataset: (4, 8, 8) for dataset in QUERY_QUOTAS}
        demo_quotas = {dataset: 256 for dataset in DEMO_QUOTAS}
    else:
        query_quotas, demo_quotas = QUERY_QUOTAS, DEMO_QUOTAS

    queries, pool = [], []
    counts, eligible_counts, source_hashes = {}, {}, {}
    for dataset, quotas in query_quotas.items():
        inputs = {}
        for name in ("eval.jsonl", "demos.jsonl"):
            source_path = args.data_root / dataset / name
            source_hashes[f"{dataset}/{name}"] = file_hash(source_path)
            inputs[name] = load_rows(args.data_root, dataset, name)
        counts[dataset] = {name: len(rows) for name, rows in inputs.items()}
        selected = split_queries(inputs["eval.jsonl"], dataset, quotas, args.seed)
        demos, eligible = select_pool(inputs["demos.jsonl"], dataset, demo_quotas[dataset], selected, args.seed)
        queries.extend(selected)
        pool.extend(demos)
        eligible_counts[dataset] = eligible
        LOG.info("%s: queries %s; demos %d/%d eligible", dataset, quotas, len(demos), eligible)

    checks = check_split(queries, pool, query_quotas, demo_quotas)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        staged = Path(tmp) / args.out.name
        staged.mkdir()
        for split in SPLITS:
            write_jsonl(staged / f"{split}.jsonl", (row for row in queries if row["split"] == split))
        write_jsonl(staged / "demo_pool.jsonl", pool)
        write_json(staged / "sources.json", {
            "seed": args.seed,
            "smoke": args.smoke,
            "query_quotas": query_quotas,
            "demo_quotas": demo_quotas,
            "inputs": counts,
            "eligible_demos": eligible_counts,
            "source_sha256": source_hashes,
            "files_sha256": {path.name: file_hash(path) for path in sorted(staged.glob("*.jsonl"))},
            "checks": checks,
        })
        staged.rename(args.out)
    LOG.info("Frozen %d queries and %d demos in %s", len(queries), len(pool), args.out)


def load_prepared(path: Path) -> tuple:
    meta = json.loads((path / "sources.json").read_text(encoding="utf-8"))
    for name, digest in meta["files_sha256"].items():
        if file_hash(path / name) != digest:
            raise ValueError(f"Frozen source file changed: {name}")
    queries = [row for split in SPLITS for row in read_jsonl(path / f"{split}.jsonl")]
    pool = list(read_jsonl(path / "demo_pool.jsonl"))
    check_split(queries, pool, meta["query_quotas"], meta["demo_quotas"])
    return queries, pool, meta


def build_banks(args: argparse.Namespace) -> None:
    queries, pool, meta = load_prepared(args.out)
    if (args.out / BANK_FILE.parent).exists():
        raise FileExistsError(f"{args.out} already has banks. Use --phase verify or choose a new --out.")
    model_hashes = clip_fingerprint(args.clip_model)
    similarity = ClipSimilarity(
        args.clip_model, args.data_root, args.cache_dir, model_hashes, args.device, args.batch_size,
    )
    builder = BankBuilder(pool, meta["seed"])

    def rows():
        for i, (query, scores) in enumerate(zip(queries, similarity.score_batches(queries, pool), strict=True)):
            if i % 1000 == 0:
                LOG.info("Candidate banks: %d/%d", i, len(queries))
            yield builder.build(query, scores)

    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        folder = Path(tmp) / BANK_FILE.parent
        folder.mkdir()
        banks = folder / BANK_FILE.name
        write_jsonl(banks, rows())
        checks = check_banks(queries, pool, read_jsonl(banks))
        write_json(folder / BANK_METADATA.name, {
            "sources_sha256": file_hash(args.out / "sources.json"),
            "banks_sha256": file_hash(banks),
            "similarity": "weighted_clip_cosine",
            "image_weight": DEFAULT_IMAGE_WEIGHT,
            "text_weight": 0.3,
            "clip_model_sha256": model_hashes,
            "bucket_quotas": BANK_QUOTAS,
            "same_task_fields": ["dataset", "source", "task_type"],
            "checks": checks,
        })
        folder.rename(args.out / BANK_FILE.parent)
    LOG.info("Validated %s", checks)


def verify(args: argparse.Namespace) -> None:
    queries, pool, meta = load_prepared(args.out)
    paths = {row["image_key"] for row in queries + pool}
    for path in paths:
        if not (args.data_root / path).is_file():
            raise FileNotFoundError(args.data_root / path)
    report = {"smoke": meta["smoke"], "sources": meta["checks"], "images_checked": len(paths)}
    banks = args.out / BANK_FILE
    if banks.exists():
        metadata = json.loads((args.out / BANK_METADATA).read_text(encoding="utf-8"))
        if metadata["sources_sha256"] != file_hash(args.out / "sources.json"):
            raise ValueError("Banks and source manifests are out of sync")
        if metadata["banks_sha256"] != file_hash(banks):
            raise ValueError("Frozen banks file changed")
        report.update(check_banks(queries, pool, read_jsonl(banks)))
    else:
        report["banks"] = "pending"
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "output")
    parser.add_argument("--out", type=Path, default=ROOT / "data/acticl")
    parser.add_argument("--phase", choices=("all", "prepare", "banks", "verify"), default="all")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--smoke", action="store_true", help="Prepare 80 queries and 1024 demos")
    parser.add_argument("--clip-model", type=Path, default=CLIP_PATH)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/acticl_cache")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.phase in ("all", "prepare"):
        prepare(args)
    if args.phase in ("all", "banks"):
        build_banks(args)
    if args.phase == "verify":
        verify(args)


if __name__ == "__main__":
    main()
