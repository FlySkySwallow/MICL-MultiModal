"""Grouped CLIP demo retriever for retrieval-augmented MICL (W3).

Default retrieval policy (all four datasets): ``image_weight = 0.7`` with the
``sentence-transformers/all-MiniLM-L6-v2`` sentence encoder for question text,
i.e. **0.7 image cosine + 0.3 text cosine** at score level. This was validated
on all four datasets (see ``results/w3_p1_w07_all/``); the old W3 per-dataset
policy remains reproducible by passing ``--text-model '' --image-weight 0.5``.

Design notes
- Image and text features are L2-normalized, then fused by ``image_weight``.
  ``image_weight=1.0`` reduces to pure image similarity; ``0.5`` is an equal
  blend. A pure-numpy :func:`fuse_features` is exposed so the grouping logic
  can be unit-tested on CPU without CLIP or a GPU.
- The demo pool is encoded once into a cosine index and cached as ``.npy``;
  the cache key includes the fused weight so different policies never collide.
- The index is built once with the largest k; smaller k values are obtained by
  truncation, which is mathematically identical (same ranking).
- Compatible with transformers 5.x, where ``get_*_features`` returns an output
  object (features in ``.pooler_output``) instead of a bare tensor.
- Text encoder: by default ``text_model_name`` loads a sentence-transformers
  model for questions. Image and text live in different embedding spaces, so
  two indices are built and their cosine scores are fused at query time with
  the same ``image_weight``. Passing ``text_model_name=None`` falls back to
  the original W3 feature-level CLIP fusion (cache filenames stay readable).
  On CIFAR-100 / Flickr30k the question is a fixed template, so the text
  cosine is constant and 0.7/0.3 is mathematically identical to image-only.
- If CLIP cannot be loaded, the retriever degrades to sequential demos and
  sets ``degraded=True`` (logged as WARNING, never silent).
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

DEFAULT_CLIP = "openai/clip-vit-base-patch32"
DEFAULT_TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_IMAGE_WEIGHT = 0.7

# Default fusion policy: 0.7 image + 0.3 text for every dataset (validated on
# all four). Kept as a dict so a per-dataset override remains possible without
# touching call sites. To restore the original W3 per-dataset policy, pass
# ``image_weight`` explicitly (e.g. 0.5) and ``text_model_name=None``.
DATASET_IMAGE_WEIGHT: dict[str, float] = {
    "cifar100": DEFAULT_IMAGE_WEIGHT,
    "flickr30k": DEFAULT_IMAGE_WEIGHT,
    "scienceqa": DEFAULT_IMAGE_WEIGHT,
    "vqav2": DEFAULT_IMAGE_WEIGHT,
}


def image_weight_for(dataset: str) -> float:
    """Return the retrieval image weight for a dataset (default 0.7)."""
    return DATASET_IMAGE_WEIGHT.get(dataset, DEFAULT_IMAGE_WEIGHT)


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def fuse_features(img_vec: np.ndarray, txt_vec: np.ndarray, image_weight: float) -> np.ndarray:
    """Fuse one L2-normalized image vector and text vector; return unit vector.

    Pure numpy so it can be tested without CLIP / torch / GPU.
    ``image_weight=1.0`` -> pure image, ``0.0`` -> pure text.
    """
    w = float(image_weight)
    iv = _l2(np.asarray(img_vec, dtype=np.float32).reshape(1, -1))
    tv = _l2(np.asarray(txt_vec, dtype=np.float32).reshape(1, -1))
    if tv.shape[1] != iv.shape[1]:
        # CLIP image/text feature dims match; guard against misuse.
        raise ValueError(f"feature dim mismatch: image={iv.shape[1]} text={tv.shape[1]}")
    return _l2(w * iv + (1.0 - w) * tv)


@dataclass
class Demo:
    image_path: str
    question: str
    answer: str
    meta: dict[str, Any] | None = None


def _feature(tensor_obj: Any) -> Any:
    """Unwrap CLIP features: Tensor in transformers<=4, output object in 5.x."""
    if hasattr(tensor_obj, "pooler_output"):
        return tensor_obj.pooler_output
    return tensor_obj


class DemoRetriever:
    def __init__(
        self,
        dataset: str = "",
        top_k: int = 8,
        clip_model: str = DEFAULT_CLIP,
        cache_dir: str = "results/_cache/retriever",
        image_weight: float | None = None,
        device: str | None = None,
        logger: logging.Logger | None = None,
        max_demos: int | None = None,
        text_model_name: str | None = DEFAULT_TEXT_MODEL,
    ) -> None:
        self.dataset = dataset
        self.top_k = int(top_k)
        self.clip_model_name = clip_model
        self.cache_dir = Path(cache_dir)
        # Explicit image_weight overrides the dataset policy.
        self.image_weight = float(
            image_weight if image_weight is not None else image_weight_for(dataset)
        )
        self.logger = logger or logging.getLogger("retriever")
        self._device = device
        self.max_demos = max_demos  # None = use all; cap for VQAv2
        self.text_model_name = text_model_name
        self._model = None
        self._processor = None
        self._text_model = None
        self._pool: list[Demo] = []
        self._index: np.ndarray | None = None
        self._text_index: np.ndarray | None = None
        self.degraded = False

    # ------------------------------------------------------------------
    # CLIP loading
    # ------------------------------------------------------------------
    def _load_clip(self) -> bool:
        if self._model is not None:
            return True
        import torch
        from transformers import CLIPModel, CLIPProcessor

        candidates: list[str] = []
        if os.path.isdir(self.clip_model_name):
            candidates.append(self.clip_model_name)
        candidates.append(self.clip_model_name)
        last_err: Exception | None = None
        for path in candidates:
            try:
                self._model = CLIPModel.from_pretrained(path).eval()
                self._processor = CLIPProcessor.from_pretrained(path)
                device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
                self._model = self._model.to(device)
                self.logger.info("CLIP loaded: %s -> %s", path, device)
                return True
            except Exception as e:  # noqa: BLE001 - try next candidate
                last_err = e
        self.degraded = True
        self.logger.warning("CLIP unavailable; retriever falls back to sequential demos: %s", last_err)
        return False

    def _load_text_model(self) -> bool:
        """Load the sentence-transformers text encoder.

        Resolution order:
          1. ``text_model_name`` as given (HF repo id or path).
          2. ``SENTENCE_TRANSFORMERS_LOCAL_MODEL`` env var -- a local snapshot
             to use when the repo id cannot be reached offline. Keeps the
             default value portable (no machine-specific path in the repo).
          3. Fall back to the CLIP text tower with a loud warning. Falling back
             silently would make results irreproducible (different fusion path).
        """
        if self._text_model is not None:
            return True
        if not self.text_model_name:
            return False
        try:
            import torch
            from sentence_transformers import SentenceTransformer
            device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
            candidates = [self.text_model_name]
            local_fallback = os.environ.get("SENTENCE_TRANSFORMERS_LOCAL_MODEL")
            if local_fallback and local_fallback not in candidates:
                candidates.append(local_fallback)
            last_err: Exception | None = None
            for name in candidates:
                try:
                    self._text_model = SentenceTransformer(name, device=device)
                    self.logger.info("Sentence encoder loaded: %s -> %s", name, device)
                    return True
                except Exception as e:  # noqa: BLE001 - try next candidate
                    last_err = e
                    self.logger.warning("Sentence encoder candidate %s failed: %s", name, e)
            raise last_err or RuntimeError("no sentence encoder candidate available")
        except Exception as e:  # noqa: BLE001
            self.logger.warning(
                "Text encoder unavailable (%s). Falling back to CLIP text tower; "
                "set SENTENCE_TRANSFORMERS_LOCAL_MODEL to a local snapshot to keep "
                "the 0.7/0.3 configuration reproducible.", e,
            )
            self.text_model_name = None
            return False

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------
    def _encode(self, image_path: str, text: str) -> np.ndarray:
        import torch
        from PIL import Image

        assert self._model is not None and self._processor is not None
        device = next(self._model.parameters()).device
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        vis = self._processor(images=image, return_tensors="pt")
        vis = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in vis.items()}
        txt = self._processor(text=[text], return_tensors="pt", padding=True, truncation=True)
        txt = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in txt.items()}
        with torch.no_grad():
            img_vecs = _feature(self._model.get_image_features(**vis))
            txt_vecs = _feature(self._model.get_text_features(**txt))
        iv = img_vecs.float().cpu().numpy()[0]
        tv = txt_vecs.float().cpu().numpy()[0]
        return fuse_features(iv, tv, self.image_weight)

    def _encode_texts(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        """Encode texts with the external sentence model; normalize to unit vectors."""
        assert self._text_model is not None
        vecs = self._text_model.encode(
            list(texts), batch_size=batch_size, normalize_embeddings=True,
            show_progress_bar=False,
        )
        return _l2(np.asarray(vecs, dtype=np.float32))

    def _encode_clip_image(self, image_path: str) -> np.ndarray:
        """CLIP image vector only, L2-normalized (P1 score-level fusion)."""
        import torch
        from PIL import Image

        assert self._model is not None and self._processor is not None
        device = next(self._model.parameters()).device
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        vis = self._processor(images=image, return_tensors="pt")
        vis = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in vis.items()}
        with torch.no_grad():
            iv = _feature(self._model.get_image_features(**vis))
        return _l2(iv.float().cpu().numpy().astype(np.float32).reshape(1, -1))[0]

    def _encode_clip_images(self, image_paths: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """Batched CLIP image-only encoding for the P1 index."""
        import torch
        from PIL import Image

        assert self._model is not None and self._processor is not None
        device = next(self._model.parameters()).device
        chunks: list[np.ndarray] = []
        for start in range(0, len(image_paths), batch_size):
            images: list[Any] = []
            with torch.no_grad():
                for p in image_paths[start : start + batch_size]:
                    with Image.open(p) as im:
                        images.append(im.convert("RGB"))
                vis = self._processor(images=images, return_tensors="pt")
                vis = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in vis.items()}
                iv = _feature(self._model.get_image_features(**vis))
            chunks.append(_l2(iv.float().cpu().numpy().astype(np.float32)))
        return np.concatenate(chunks, axis=0)

    def _encode_batch(self, pairs: Sequence[tuple[str, str]], batch_size: int = 64) -> np.ndarray:
        """Batched encoding for index construction (same math as :meth:`_encode`)."""
        import torch
        from PIL import Image

        assert self._model is not None and self._processor is not None
        device = next(self._model.parameters()).device
        chunks: list[np.ndarray] = []
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            images: list[Any] = []
            texts: list[str] = []
            for image_path, text in chunk:
                with Image.open(image_path) as im:
                    images.append(im.convert("RGB"))
                texts.append(text)
            vis = self._processor(images=images, return_tensors="pt")
            vis = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in vis.items()}
            txt = self._processor(text=texts, return_tensors="pt", padding=True, truncation=True)
            txt = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in txt.items()}
            with torch.no_grad():
                img_vecs = _feature(self._model.get_image_features(**vis))
                txt_vecs = _feature(self._model.get_text_features(**txt))
            iv = img_vecs.float().cpu().numpy()
            tv = txt_vecs.float().cpu().numpy()
            w = self.image_weight
            fused = _l2(w * _l2(iv) + (1.0 - w) * _l2(tv)).astype(np.float32)
            chunks.append(fused)
        return np.concatenate(chunks, axis=0)

    # ------------------------------------------------------------------
    # Index
    # ------------------------------------------------------------------
    def _cache_path(self, kind: str = "fused") -> Path:
        fingerprint = "|".join(f"{d.image_path}::{d.question}" for d in self._pool)
        if kind == "text" and self.text_model_name:
            fingerprint += f"::text_model={self.text_model_name}"
        digest = hashlib.md5(fingerprint.encode("utf-8")).hexdigest()[:16]
        if kind in ("image", "text"):
            # These indices are weight-independent; share them across weights.
            return self.cache_dir / f"index_{digest}_{kind}.npy"
        return self.cache_dir / f"index_{digest}_w{self.image_weight:.2f}_{kind}.npy"

    def _legacy_index_path(self, kind: str) -> Path | None:
        """Old P1 caches embedded the weight in the filename; reuse them."""
        new = self._cache_path(kind)
        matches = sorted(self.cache_dir.glob(new.name.replace(f"_{kind}.npy", f"_w*_{kind}.npy")))
        return matches[0] if matches else None

    def build_index(
        self, demos: Sequence[Demo], use_cache: bool = True, sequential_only: bool = False
    ) -> None:
        pool = list(demos)
        if self.max_demos is not None and len(pool) > self.max_demos:
            pool = pool[: self.max_demos]
            self.logger.info("Demo pool capped to %d (max_demos)", self.max_demos)
        self._pool = pool
        if not self._pool:
            self._index = None
            return

        if sequential_only:
            # CPU dry-run: never touch CLIP. Sequential demos keep the
            # scaffolding (image count = k+1, scoring, curves) testable.
            self._index = None
            self.degraded = True
            self.logger.info("Sequential-only index (dry-run): %d demos, no CLIP", len(pool))
            return

        # ---- P1 path: separate CLIP-image + sentence-text indices ----
        # Different embedding dims (512 vs 384) make score-level fusion the
        # natural choice; the default path below keeps feature-level fusion.
        if self.text_model_name:
            cache_img = self._cache_path("image")
            cache_txt = self._cache_path("text")
            if use_cache and not (cache_img.exists() and cache_txt.exists()):
                old_img, old_txt = self._legacy_index_path("image"), self._legacy_index_path("text")
                if old_img and old_txt:
                    cache_img, cache_txt = old_img, old_txt
            if use_cache and cache_img.exists() and cache_txt.exists():
                try:
                    self._index = _l2(np.load(cache_img).astype(np.float32))
                    self._text_index = _l2(np.load(cache_txt).astype(np.float32))
                    self.logger.info(
                        "P1 index cache hit: image=%s text=%s",
                        self._index.shape, self._text_index.shape,
                    )
                    return
                except Exception as e:  # noqa: BLE001
                    self.logger.warning("P1 index cache corrupt, rebuilding: %s", e)
                    self._index = None
                    self._text_index = None
            if not self._load_clip() or not self._load_text_model():
                self._index = None
                self._text_index = None
                return
            self._index = self._encode_clip_images([d.image_path for d in self._pool])
            self._text_index = self._encode_texts([d.question for d in self._pool])
            cache_img.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_img, self._index)
            np.save(cache_txt, self._text_index)
            self.logger.info(
                "P1 indices built: image=%s text=%s (text_model=%s)",
                self._index.shape, self._text_index.shape, self.text_model_name,
            )
            return

        # ---- Default path: CLIP fused image+text feature index ----
        cache = self._cache_path()
        if not cache.exists():
            # Backward compatibility with the pre-P1 cache filename.
            legacy = cache.with_name(cache.name.replace("_fused.npy", ".npy"))
            if legacy.exists():
                cache = legacy
        if use_cache and cache.exists():
            try:
                self._index = _l2(np.load(cache).astype(np.float32))
                self.logger.info("Index cache hit: %s %s", cache.name, self._index.shape)
                return
            except Exception as e:  # noqa: BLE001
                self.logger.warning("Index cache corrupt, rebuilding: %s", e)

        if not self._load_clip():
            self._index = None
            return

        pairs = [(d.image_path, d.question) for d in self._pool]
        self._index = self._encode_batch(pairs)
        self.logger.info(
            "Encoded %d demos (dataset=%s, image_weight=%.2f)",
            len(self._pool), self.dataset, self.image_weight,
        )
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, self._index)
        self.logger.info("Index built and cached: %s %s", cache.name, self._index.shape)

    def retrieve(
        self, image_path: str, question: str, top_k: int | None = None
    ) -> tuple[list[Demo], list[float]]:
        """Return (top-k demos, cosine scores). ``top_k`` overrides self.top_k.

        When CLIP is unavailable, falls back to the first-k demos in order.
        """
        k = int(top_k) if top_k is not None else self.top_k
        k = min(k, len(self._pool))
        if self._index is None or not self._load_clip():
            self.degraded = True
            return self._pool[:k], [0.0] * k

        if self.text_model_name and self._text_index is not None and self._load_text_model():
            # P1: score-level fusion of independent image/text cosine scores.
            q_img = self._encode_clip_image(image_path)
            q_txt = self._encode_texts([question])[0]
            s_img = self._index @ q_img
            s_txt = self._text_index @ q_txt
            w = self.image_weight
            scores = w * s_img + (1.0 - w) * s_txt
        else:
            # Default: feature-level fusion with the CLIP text tower.
            q_vec = self._encode(image_path, question).reshape(-1)  # (1,512) -> (512,)
            scores = self._index @ q_vec

        idx = np.argsort(-scores)[:k].tolist()
        return [self._pool[i] for i in idx], [float(scores[i]) for i in idx]
