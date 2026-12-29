"""Cached CLIP features and batched image/text cosine scores for ActICL."""

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
from pathlib import Path

import numpy as np

from src.acticl.bank import Row, file_hash
from src.retriever import DEFAULT_IMAGE_WEIGHT, DemoRetriever, _feature, _l2

log = logging.getLogger(__name__)


def clip_fingerprint(model_path: Path) -> dict[str, str]:
    # Local safetensors weights work with the project's existing PyTorch.
    names = ("model.safetensors", "config.json", "preprocessor_config.json",
             "tokenizer.json", "tokenizer_config.json")
    if not (model_path / names[0]).is_file():
        raise FileNotFoundError(f"CLIP safetensors weights missing: {model_path / names[0]}")
    return {name: file_hash(model_path / name) for name in names}


class ClipSimilarity:
    def __init__(
        self, model_path: Path, data_root: Path, cache_dir: Path,
        model_hashes: dict[str, str], device: str, batch_size: int,
    ) -> None:
        self.retriever = DemoRetriever(
            clip_model=str(model_path), device=device, text_model_name=None
        )
        self.data_root = data_root
        self.device = device
        self.batch_size = batch_size
        # Keep encoding chunks independent of the batch size used for inference.
        fingerprint = hashlib.sha256(json.dumps(model_hashes, sort_keys=True).encode()).hexdigest()
        self.cache_dir = cache_dir / fingerprint
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _load_encoder(self) -> None:
        if not self.retriever._load_clip():
            raise RuntimeError("Unable to load CLIP weights. See the loader warning above.")

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        import torch

        model = self.retriever._model
        processor = self.retriever._processor
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                tokens = processor(
                    text=texts[start:start + self.batch_size],
                    return_tensors="pt", padding=True, truncation=True, max_length=77,
                ).to(self.device)
                features = _feature(model.get_text_features(**tokens))
                chunks.append(_l2(features.float().cpu().numpy()))
        return np.concatenate(chunks)

    def _encode(self, keys: list[str], channel: str) -> np.ndarray:
        chunks = []
        chunk_size = 512
        for start in range(0, len(keys), chunk_size):
            keys_chunk = keys[start:start + chunk_size]
            cache_keys = keys_chunk
            if channel == "image":
                paths = [self.data_root / key for key in keys_chunk]
                stats = [p.stat() for p in paths]
                cache_keys = [(k, s.st_size, s.st_mtime_ns) for k, s in zip(keys_chunk, stats)]
            digest = hashlib.sha256(
                json.dumps(cache_keys, ensure_ascii=False).encode()
            ).hexdigest()
            cache_path = self.cache_dir / f"{channel}-{digest}.npy"
            if cache_path.exists():
                vectors = np.load(cache_path, allow_pickle=False)
            else:
                self._load_encoder()
                if channel == "image":
                    vectors = self.retriever._encode_clip_images(
                        [str(p) for p in paths], batch_size=self.batch_size
                    )
                else:
                    vectors = self._encode_texts(keys_chunk)
                with tempfile.TemporaryDirectory(dir=self.cache_dir) as tmp:
                    staged = Path(tmp) / cache_path.name
                    np.save(staged, vectors, allow_pickle=False)
                    # Concurrent equivalent builds may both compute these vectors.
                    # Only publish a complete array.
                    staged.replace(cache_path)
            if vectors.ndim != 2 or len(vectors) != len(keys_chunk) or not np.isfinite(vectors).all():
                raise ValueError(f"Invalid encoder cache values or shape: {cache_path}")
            chunks.append(vectors)
            if start == 0 or (start // chunk_size + 1) % 10 == 0 or start + chunk_size >= len(keys):
                log.info("CLIP %s features: %d/%d", channel, min(start + chunk_size, len(keys)), len(keys))
        return np.concatenate(chunks)

    def score_batches(self, queries: list[Row], pool: list[Row]):
        def encode_field(field: str, channel: str) -> tuple[np.ndarray, np.ndarray]:
            keys = sorted({str(row[field]) for row in queries + pool})
            vectors = self._encode(keys, channel)
            by_key = {key: i for i, key in enumerate(keys)}
            query_indices = [by_key[str(row[field])] for row in queries]
            pool_indices = [by_key[str(row[field])] for row in pool]
            return vectors[query_indices], vectors[pool_indices]

        query_images, pool_images = encode_field("image_key", "image")
        query_texts, pool_texts = encode_field("question", "text")
        weight = np.float32(DEFAULT_IMAGE_WEIGHT)
        for start in range(0, len(queries), 64):
            stop = start + 64
            scores = query_images[start:stop] @ pool_images.T
            scores *= weight
            scores += (np.float32(1) - weight) * (query_texts[start:stop] @ pool_texts.T)
            yield from scores


class GoalSearch:
    """Three-channel exact search over the current bank with reciprocal-rank fusion."""

    def __init__(self, encoder: ClipSimilarity, rows: list[Row]) -> None:
        from functools import lru_cache

        keys = sorted({row["image_key"] for row in rows})
        vectors = encoder._encode(keys, "image")
        self.images = dict(zip(keys, vectors, strict=True))
        keys = sorted({row["question"] for row in rows})
        vectors = encoder._encode(keys, "text")
        self.texts = dict(zip(keys, vectors, strict=True))

        @lru_cache(maxsize=1024)
        def goal_vector(text: str) -> np.ndarray:
            encoder._load_encoder()
            return encoder._encode_texts([text])[0]

        self.goal_vector = goal_vector

    def for_bank(self, bank: list[Row]):
        from src.acticl.actions import SearchGoal

        images = np.stack([self.images[row["image_key"]] for row in bank])
        texts = np.stack([self.texts[row["question"]] for row in bank])

        def search(goal: SearchGoal, seen: set[str]) -> list[str]:
            rankings = []
            if goal.references:
                reference = np.mean([self.images[key] for key in goal.references], axis=0)
                rankings.append(images @ reference)
            if goal.visual:
                rankings.append(images @ self.goal_vector(goal.visual))
            if goal.textual:
                rankings.append(texts @ self.goal_vector(goal.textual))
            return fuse_rankings(bank, rankings, seen)

        return search


def fuse_rankings(bank: list[Row], channels: list[np.ndarray], seen: set[str]) -> list[str]:
    fused: dict[int, float] = {}
    for scores in channels:
        for rank, index in enumerate(np.argsort(-scores, kind="stable")[:25], 1):
            fused[index] = fused.get(index, 0.0) + 1.0 / (60 + rank)
    unseen = (i for i in fused if bank[i]["id"] not in seen)
    return [bank[i]["id"] for i in sorted(unseen, key=lambda i: (-fused[i], i))[:6]]
