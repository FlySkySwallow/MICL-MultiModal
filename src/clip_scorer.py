"""CLIP image-text cosine scorer used for Flickr30k caption evaluation.

Flickr30k is a generative captioning task: exact-match would be almost
always zero, so we score a predicted caption by CLIP image-text similarity
relative to the best reference caption. If CLIP is unavailable the caller
falls back to a token-F1 proxy (see metrics.py) and marks it explicitly.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np


DEFAULT_CLIP_LOCAL = (
    "D:/caches/huggingface/models--openai--clip-vit-base-patch32/"
    "snapshots/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
)


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def _feature(torch_obj: Any) -> Any:
    """Unwrap CLIP feature output across transformers versions.

    transformers <= 4.x returns a Tensor from get_*_features; 5.x returns a
    BaseModelOutputWithPooling whose ``pooler_output`` is the 512-d embedding.
    """
    if hasattr(torch_obj, "pooler_output"):
        return torch_obj.pooler_output
    return torch_obj


class CLIPScorer:
    """Stateless scorer: cosine(image, text) using CLIP ViT-B/32."""

    def __init__(self, model_name: str = DEFAULT_CLIP_LOCAL, logger: logging.Logger | None = None) -> None:
        self.model_name = model_name
        self.logger = logger or logging.getLogger("clip_scorer")
        self._model = None
        self._processor = None
        self.available = False

    def load(self) -> bool:
        if self.available:
            return True
        import torch
        from transformers import CLIPModel, CLIPProcessor

        candidates = [self.model_name]
        if os.path.isdir(DEFAULT_CLIP_LOCAL):
            candidates.append(DEFAULT_CLIP_LOCAL)
        candidates.append("openai/clip-vit-base-patch32")

        last_err: Exception | None = None
        for path in candidates:
            try:
                self._model = CLIPModel.from_pretrained(path).eval()
                self._processor = CLIPProcessor.from_pretrained(path)
                device = "cuda" if torch.cuda.is_available() else "cpu"
                self._model = self._model.to(device)
                self.available = True
                self.logger.info("CLIP scorer loaded: %s -> %s", path, device)
                return True
            except Exception as e:  # noqa: BLE001
                last_err = e
        self.logger.warning("CLIP scorer unavailable, caption scoring falls back to token-F1: %s", last_err)
        return False

    def similarity(self, image_path: str, caption: str) -> float | None:
        """Cosine similarity between an image and a caption, in [-1, 1]."""
        if not self.load():
            return None
        import torch
        from PIL import Image

        assert self._model is not None and self._processor is not None
        device = next(self._model.parameters()).device
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        vis = self._processor(images=image, return_tensors="pt")
        vis = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in vis.items()}
        txt = self._processor(text=[caption], return_tensors="pt", padding=True, truncation=True)
        txt = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in txt.items()}
        with torch.no_grad():
            v = _feature(self._model.get_image_features(**vis))
            t = _feature(self._model.get_text_features(**txt))
        return float((_l2(v.float().cpu().numpy()) @ _l2(t.float().cpu().numpy()).T)[0, 0])
