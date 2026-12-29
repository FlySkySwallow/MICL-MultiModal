"""Build and validate the frozen ActICL query splits and demo banks."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

SPLITS = ("sft_source", "rl", "held_out")
QUERY_QUOTAS = {
    "scienceqa": (413, 826, 827),
    "vqav2": (1600, 3200, 3200),
    "flickr30k": (800, 1600, 1600),
    "cifar100": (1187, 2374, 2373),
}
DEMO_QUOTAS = {"scienceqa": 4000, "vqav2": 20000, "flickr30k": 10000, "cifar100": 16000}
BANK_QUOTAS = {"same_task": 128, "similar": 64, "cross_dataset": 64, "fill": 256}
FIXED_SHOTS = 4
BANK_FILE = Path("banks/records.jsonl")
BANK_METADATA = Path("banks/metadata.json")

Row = dict[str, Any]


def read_jsonl(path: Path) -> Iterable[Row]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[Row]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rng_for(seed: int, key: str) -> random.Random:
    return random.Random(f"{seed}:{key}")


def load_rows(data_root: Path, dataset: str, filename: str) -> list[Row]:
    rows = []
    ids = set()
    checked_paths: dict[str, str] = {}
    for raw in read_jsonl(data_root / dataset / filename):
        row_id = f"{dataset}:{raw['id']}"
        if row_id in ids:
            raise ValueError(f"Duplicate record ID {row_id} in {dataset}/{filename}")
        if not raw.get("question") or not raw.get("answers"):
            raise ValueError(f"Missing question or answers for {row_id}")
        ids.add(row_id)
        image = raw["image_path"]
        if image not in checked_paths:
            path = (data_root / dataset / image).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            checked_paths[image] = path.relative_to(data_root.resolve()).as_posix()
        image_key = checked_paths[image]
        rows.append({**raw, "id": row_id, "source_id": raw["id"],
                     "dataset": dataset, "image_key": image_key})
    return rows


def split_queries(rows: list[Row], dataset: str, counts: tuple[int, ...], seed: int) -> list[Row]:
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        groups[row["image_key"]].append(row)
    rng = rng_for(seed, f"{dataset}:split")
    keys = sorted(groups)
    rng.shuffle(keys)
    remaining = deque(keys)
    selected: dict[str, list[Row]] = {}
    # Reserve the evaluation images first; discard any unused questions from
    # the final group of a split to keep its image exclusive to that split.
    for split, count in reversed(tuple(zip(SPLITS, counts))):
        subset = []
        while len(subset) < count:
            if not remaining:
                raise ValueError(f"{dataset}: insufficient disjoint image groups for {split}")
            group = groups[remaining.popleft()]
            rng.shuffle(group)
            subset.extend(group[:count - len(subset)])
        rng.shuffle(subset)
        selected[split] = [{**row, "split": split} for row in subset]
    for index, row in enumerate(selected["rl"]):
        row["n_shots"] = FIXED_SHOTS if index % 2 == 0 else None
    return [row for split in SPLITS for row in selected[split]]


def select_pool(
    rows: list[Row], dataset: str, count: int, queries: list[Row], seed: int
) -> tuple[list[Row], int]:
    held_out_images = {r["image_key"] for r in queries if r["split"] == "held_out"}
    query_ids = {r["id"] for r in queries}
    eligible = [r for r in rows if r["id"] not in query_ids and r["image_key"] not in held_out_images]
    if len(eligible) < count:
        raise ValueError(f"{dataset}: {len(eligible)} eligible demos for quota {count}")
    return rng_for(seed, f"{dataset}:pool").sample(eligible, count), len(eligible)


def group_key(row: Row) -> tuple[str, str, str]:
    return row["dataset"], row["source"], row["task_type"]


class BankBuilder:
    def __init__(self, pool: list[Row], seed: int) -> None:
        self.pool = pool
        self.seed = seed
        self.groups: dict[tuple[str, str, str], list[int]] = defaultdict(list)
        self.cross_dataset: dict[str, list[int]] = {dataset: [] for dataset in DEMO_QUOTAS}
        self.groups_by_image: dict[str, list[int]] = defaultdict(list)
        for i, row in enumerate(pool):
            self.groups_by_image[row["image_key"]].append(i)
            self.groups[group_key(row)].append(i)
            for dataset, other_indices in self.cross_dataset.items():
                if row["dataset"] != dataset:
                    other_indices.append(i)

    def build(self, query: Row, scores: np.ndarray) -> Row:
        rng = rng_for(self.seed, query["id"])
        used = set(self.groups_by_image.get(query["image_key"], ()))
        indices: list[int] = []
        counts = {}

        def sample_bucket(name: str, candidates: Sequence[int], count: int) -> None:
            chosen = []
            # Uniformly sample from eligible candidates. In the common case
            # a small draw avoids walking the entire pool per query.
            if len(candidates) > 4 * (count + len(used)):
                while len(chosen) < count:
                    i = rng.choice(candidates)
                    if i not in used:
                        chosen.append(i)
                        used.add(i)
            else:
                eligible = [i for i in candidates if i not in used]
                chosen = rng.sample(eligible, min(count, len(eligible)))
                used.update(chosen)
            indices.extend(chosen)
            counts[name] = len(chosen)

        sample_bucket("same_task", self.groups.get(group_key(query), []), BANK_QUOTAS["same_task"])
        rankings = scores.copy()
        rankings[list(used)] = -np.inf
        # Include every tie at the cutoff, then break ties by stable pool index.
        limit = BANK_QUOTAS["similar"]
        cutoff = np.partition(rankings, -limit)[-limit]
        above = np.flatnonzero(rankings > cutoff)
        equal = np.flatnonzero(rankings == cutoff)[:limit - len(above)]
        top = sorted(np.concatenate((above, equal)), key=lambda i: (-rankings[i], i))
        top = [int(i) for i in top if np.isfinite(rankings[i])]
        indices.extend(top)
        used.update(top)
        counts["similar"] = len(top)

        sample_bucket("cross_dataset", self.cross_dataset[query["dataset"]], BANK_QUOTAS["cross_dataset"])
        sample_bucket("fill", range(len(self.pool)), sum(BANK_QUOTAS.values()) - len(indices))
        if len(indices) != sum(BANK_QUOTAS.values()):
            raise ValueError(f"Insufficient candidates for {query['id']}")
        result = {"query_id": query["id"], "bucket_counts": counts}
        if query["split"] == "held_out":
            best = sorted(indices, key=lambda i: (-scores[i], i))[:FIXED_SHOTS]
            result["retrieve_demo_ids"] = [self.pool[i]["id"] for i in best]
        rng.shuffle(indices)
        result["demo_ids"] = [self.pool[i]["id"] for i in indices]
        return result


def check_split(
    queries: list[Row], pool: list[Row], query_quotas: dict, demo_quotas: dict
) -> dict:
    query_counts = Counter((row["dataset"], row["split"]) for row in queries)
    expected = Counter({
        (dataset, split): n
        for dataset, counts in query_quotas.items() for split, n in zip(SPLITS, counts)
    })
    if query_counts != expected:
        raise ValueError("Unexpected query split counts")
    demo_counts = Counter(row["dataset"] for row in pool)
    if demo_counts != demo_quotas:
        raise ValueError("Unexpected demo counts")
    query_ids = {row["id"] for row in queries}
    demo_ids = {row["id"] for row in pool}
    if len(query_ids) != len(queries) or len(demo_ids) != len(pool) or query_ids & demo_ids:
        raise ValueError("Duplicate or overlapping query/demo IDs")
    image_splits = {}
    for row in queries:
        previous = image_splits.setdefault(row["image_key"], row["split"])
        if previous != row["split"]:
            raise ValueError(f"Image appears in multiple splits: {row['image_key']}")
    if any(image_splits.get(row["image_key"]) == "held_out" for row in pool):
        raise ValueError("A held-out image appears in the demo pool")
    for dataset in query_quotas:
        requests = Counter(
            row["n_shots"] for row in queries
            if row["dataset"] == dataset and row["split"] == "rl"
        )
        count = query_counts[dataset, "rl"]
        if requests != {FIXED_SHOTS: (count + 1) // 2, None: count // 2}:
            raise ValueError(f"Unexpected fixed/adaptive RL requests for {dataset}")
    return {
        "queries": {
            ds: {split: query_counts[ds, split] for split in SPLITS} for ds in query_quotas
        },
        "pool": dict(demo_counts),
        "query_id_overlap": 0,
        "image_overlap_between_query_splits": 0,
        "held_out_image_overlap_with_pool": 0,
    }


def check_banks(queries: list[Row], pool: list[Row], banks: Iterable[Row]) -> dict:
    demo_images = {row["id"]: row["image_key"] for row in pool}
    queries_by_id = {row["id"]: row for row in queries}
    checked = set()
    shortage = Counter()
    size = sum(BANK_QUOTAS.values())
    for bank in banks:
        query_id = bank["query_id"]
        if query_id in checked or query_id not in queries_by_id:
            raise ValueError(f"Duplicate or unknown query in banks: {query_id}")
        checked.add(query_id)
        query = queries_by_id[query_id]
        ids = set(bank["demo_ids"])
        if len(bank["demo_ids"]) != size or len(ids) != size:
            raise ValueError(f"Unexpected bank size or duplicate demos for {query_id}")
        for demo_id in ids:
            if demo_id not in demo_images or demo_images[demo_id] == query["image_key"]:
                raise ValueError(f"Unknown or same-image demo {demo_id} for {query_id}")
        counts = bank["bucket_counts"]
        if counts.keys() != BANK_QUOTAS.keys() or sum(counts.values()) != size:
            raise ValueError(f"Wrong bucket counts for {query_id}: {counts}")
        for key in ("same_task", "similar", "cross_dataset"):
            if not 0 <= counts[key] <= BANK_QUOTAS[key]:
                raise ValueError(f"Wrong {key} quota for {query_id}: {counts[key]}")
            shortage[key] += BANK_QUOTAS[key] - counts[key]
        if query["split"] == "held_out":
            retrieval = set(bank["retrieve_demo_ids"])
            if len(bank["retrieve_demo_ids"]) != FIXED_SHOTS or len(retrieval) != FIXED_SHOTS or retrieval - ids:
                raise ValueError(f"Wrong fixed-shot retrieval ranking for {query_id}")
    if checked != queries_by_id.keys():
        raise ValueError("One or more queries are missing banks")
    return {"banks": len(checked), "demos_per_bank": size, "total_bucket_shortfall": dict(shortage)}
