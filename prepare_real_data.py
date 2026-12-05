#!/usr/bin/env python3
"""Convert four public multimodal datasets into a unified MICL JSONL format.

Dataset archive:
    https://pan.baidu.com/s/1gNz3fIznbEeyzuTriTkSLQ?pwd=nuaa  (extraction code: nuaa)

Supported datasets (expected on-disk layout is documented in README.md):
    scienceqa  -- lmms-lab/ScienceQA-IMG (parquet, embedded images)
    vqav2      -- VQAv2 (parquet or images + Questions/Answers JSON)
    flickr30k  -- Flickr30k (parquet or images + captions)
    cifar100   -- cifar100 (parquet, embedded images)

Output (one folder per dataset):
    <out_root>/<name>/demos.jsonl     demo pool
    <out_root>/<name>/eval.jsonl      evaluation set
    <out_root>/<name>/images/*.png    extracted images

Unified sample schema:
    id, image_path, question, answer, answers(list), task_type, source

Dependencies:
    pip install pandas pyarrow pillow
    python prepare_real_data.py --dataset scienceqa --max-samples 100

Paths are relative to this script's directory by default, so the repository is
portable: raw datasets go in ./datasets/<name>/ and processed output in ./output/.
Use --root / --out-root to override for local experiments.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import random
import re
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

# ---------------------------------------------------------------------------
# Paths (portable: everything relative to this script)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASETS_DIR = PROJECT_ROOT / "datasets"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"

# Raw dataset roots, relative to ./datasets/. Override with --root.
DEFAULT_ROOTS = {
    "scienceqa": DEFAULT_DATASETS_DIR / "ScienceQA-IMG",
    "vqav2": DEFAULT_DATASETS_DIR / "VQAv2",
    "flickr30k": DEFAULT_DATASETS_DIR / "flickr30k",
    "cifar100": DEFAULT_DATASETS_DIR / "cifar100",
}

logger = logging.getLogger("prepare_real")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", "%H:%M:%S"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Self-contained utilities (no external project modules required)
# ---------------------------------------------------------------------------
def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _require_pandas() -> Any:
    try:
        import pandas as pd

        return pd
    except ImportError as e:  # pragma: no cover
        raise SystemExit(
            "pandas + pyarrow are required. Install with:\n"
            "  pip install pandas pyarrow pillow"
        ) from e


def _iter_parquet_files(files: list[Path]) -> Iterable[dict[str, Any]]:
    """Yield one dict per row from a list of parquet files (each read once)."""
    pd = _require_pandas()
    for f in files:
        logger.info("Reading parquet: %s", f)
        df = pd.read_parquet(f)
        for _, row in df.iterrows():
            yield row.to_dict()


def _iter_parquet(root: str | Path, split: str | None = None) -> Iterable[dict[str, Any]]:
    """Yield rows from parquet files under root, optionally filtered by split."""
    root = Path(root)
    files = sorted(root.rglob("*.parquet"))
    if split:
        alias = {
            "train": ("train",),
            "validation": ("val", "valid"),
            "test": ("test",),
        }.get(split, (split,))
        files = [f for f in files if any(a in str(f).lower() for a in alias)]
    if not files:
        raise FileNotFoundError(f"No parquet files found under {root} (split={split})")
    yield from _iter_parquet_files(files)


def _as_list(value: Any) -> list[Any]:
    """Safely convert numpy arrays / tuples / None to list."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    try:
        return list(value)
    except TypeError:
        return [value]


def _str_value(value: Any) -> str:
    """Turn a parquet scalar / structured option into readable text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("text", "label", "name", "value"):
            if key in value:
                return str(value[key])
    return str(value)


def _image_from_value(value: Any) -> Image.Image | None:
    """Convert a parquet image field (bytes / dict / PIL) to PIL.Image."""
    if value is None:
        return None
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict):
        value = value.get("bytes") or value.get("image") or value.get("path")
    if isinstance(value, (bytes, bytearray)):
        try:
            return Image.open(io.BytesIO(value)).convert("RGB")
        except Exception:  # noqa: BLE001
            return None
    if isinstance(value, str) and Path(value).exists():
        return Image.open(value).convert("RGB")
    return None


def _save_row_image(row: dict[str, Any], image_dir: Path, sample_id: str,
                    image_key: str = "image") -> str | None:
    """Save a sample's image as PNG, return its relative path."""
    img = _image_from_value(row.get(image_key))
    if img is None:
        return None
    rel = f"images/{sample_id}.png"
    img.save(image_dir / f"{sample_id}.png")
    return rel


def _split_save(rows: list[dict[str, Any]], out_root: Path, name: str,
                seed: int, eval_ratio: float) -> None:
    """Shuffle by seed and split into demo pool and eval set."""
    rng = random.Random(seed)
    rows = list(rows)
    rng.shuffle(rows)
    n_eval = max(1, int(len(rows) * eval_ratio))
    eval_rows, demo_rows = rows[:n_eval], rows[n_eval:]
    write_jsonl(out_root / name / "demos.jsonl", demo_rows)
    write_jsonl(out_root / name / "eval.jsonl", eval_rows)
    logger.info(
        "%s split done: demo=%d, eval=%d -> %s", name, len(demo_rows), len(eval_rows), out_root / name
    )


def _limit(rows: list[dict[str, Any]], max_samples: int | None) -> list[dict[str, Any]]:
    if max_samples is None or len(rows) <= max_samples:
        return rows
    return rows[:max_samples]


# ---------------------------------------------------------------------------
# ScienceQA-IMG (lmms-eval parquet)
# ---------------------------------------------------------------------------
def prepare_scienceqa(root: str | Path, out_root: Path, seed: int, max_samples: int | None,
                      eval_ratio: float) -> None:
    """ScienceQA-IMG: choices/answer(int) -> text answer, keep subject/topic."""
    root = Path(root)
    image_dir = ensure_dir(out_root / "scienceqa" / "images")
    files = sorted(root.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No ScienceQA parquet files found under {root}")

    def split_of(path: Path) -> str:
        low = str(path).lower()
        if any(k in low for k in ("validation", "valid", "val-", "/val", "\\val")):
            return "validation"
        if "test" in low:
            return "test"
        return "train"

    rows: list[dict[str, Any]] = []
    # Each parquet file belongs to exactly one split (avoids duplicate reads).
    for split in ("train", "validation", "test"):
        split_files = [f for f in files if split_of(f) == split]
        if not split_files:
            continue
        for raw in _iter_parquet_files(split_files):
            img_rel = _save_row_image(raw, image_dir, f"sqa_{len(rows):05d}")
            if img_rel is None:
                continue
            choices = [_str_value(c) for c in _as_list(raw.get("choices"))]
            ans_idx = raw.get("answer")
            try:
                ans_idx = int(ans_idx)
                answer_text = choices[ans_idx] if 0 <= ans_idx < len(choices) else str(ans_idx)
            except (TypeError, ValueError):
                answer_text = str(ans_idx)
            hint = str(raw.get("hint") or "").strip()
            question = str(raw.get("question") or "")
            if hint:
                question = f"Context: {hint}\n{question}"
            if choices:
                options = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(choices))
                question = f"{question}\nOptions:\n{options}\nAnswer with the option text."
            rows.append({
                "id": f"sqa_{len(rows):05d}",
                "image_path": img_rel,
                "question": question,
                "answer": answer_text,
                "answers": [answer_text],
                "task_type": str(raw.get("subject") or raw.get("topic") or "scienceqa"),
                "source": "scienceqa",
                "split": split,
            })
            if max_samples is not None and len(rows) >= max_samples:
                break
        if max_samples is not None and len(rows) >= max_samples:
            break
    _split_save(_limit(rows, max_samples), out_root, "scienceqa", seed, eval_ratio)


# ---------------------------------------------------------------------------
# VQAv2 (images + JSON annotations)
# ---------------------------------------------------------------------------
def prepare_vqav2(root: str | Path, out_root: Path, seed: int, max_samples: int | None,
                  eval_ratio: float) -> None:
    """VQAv2: build image/question pairs from questions JSON and annotations JSON.

    Expected layouts (either works):
        <root>/questions/Questions_train2014.json + <root>/images/train2014/*.jpg
        <root>/vqa_v2.json (merged JSONL/JSON: question/image_path/answers)
    """
    root = Path(root)
    image_dir = ensure_dir(out_root / "vqav2" / "images")
    rows: list[dict[str, Any]] = []

    # Prefer lmms-lab parquet版 (embedded images, no separate COCO download).
    parquet_files = sorted(root.rglob("*.parquet"))
    if parquet_files:
        for raw in _iter_parquet_files(parquet_files):
            img_rel = _save_row_image(raw, image_dir, f"vqa_{len(rows):05d}")
            if img_rel is None:
                continue
            answers: list[str] = []
            for item in _as_list(raw.get("answers")):
                text = item.get("answer") if isinstance(item, dict) else item
                if text is not None and str(text).strip():
                    answers.append(str(text).strip())
            if not answers:
                fallback = raw.get("multiple_choice_answer")
                if fallback:
                    answers = [str(fallback)]
            if not answers:
                continue
            rows.append({
                "id": f"vqa_{len(rows):05d}",
                "image_path": img_rel,
                "question": str(raw.get("question") or ""),
                "answer": answers[0],
                "answers": answers,
                "task_type": str(raw.get("answer_type") or "vqa"),
                "source": "vqav2",
            })
            if max_samples is not None and len(rows) >= max_samples:
                break
        _split_save(_limit(rows, max_samples), out_root, "vqav2", seed, eval_ratio)
        return

    merged = root / "vqa_v2.json"
    if merged.exists():
        with open(merged, "r", encoding="utf-8") as f:
            content = f.read().strip()
        data = json.loads(content) if content.startswith("[") else [
            json.loads(line) for line in content.splitlines() if line.strip()
        ]
        for i, item in enumerate(data):
            img = _save_row_image(
                {"image": item.get("image_path") or item.get("image")}, image_dir, f"vqa_{i:05d}"
            )
            if img is None:
                continue
            answers = item.get("answers") or [item.get("answer", "")]
            rows.append({
                "id": f"vqa_{i:05d}",
                "image_path": img,
                "question": str(item.get("question", "")),
                "answer": str(answers[0]),
                "answers": [str(a) for a in answers],
                "task_type": "vqa",
                "source": "vqav2",
            })
    else:
        # Official VQAv2 format: questions + annotations
        q_files = sorted((root / "questions").glob("*questions*.json")) or sorted(root.glob("*questions*.json"))
        a_files = sorted((root / "annotations").glob("*annotations*.json")) or sorted(root.glob("*answers*.json"))
        if not q_files:
            raise FileNotFoundError(
                f"No VQAv2 questions JSON found under {root}\n"
                "Download v2_Questions_Train_mscoco.zip / v2_Questions_Val_mscoco.zip "
                "and extract into <root>/questions/"
            )
        qid_to_answers: dict[int, list[str]] = {}
        for af in a_files:
            with open(af, "r", encoding="utf-8") as f:
                ann = json.load(f)
            for a in ann.get("annotations", []):
                texts = [str(x["answer"]) for x in a.get("answers", []) if x.get("answer")]
                if texts:
                    qid_to_answers[int(a["question_id"])] = texts
        img_root = root / "images"
        for qf in q_files:
            with open(qf, "r", encoding="utf-8") as f:
                qs = json.load(f)
            for q in qs.get("questions", []):
                answers = qid_to_answers.get(int(q["question_id"]))
                if not answers:
                    continue
                img_name = q.get("image_name") or f"COCO_train2014_{int(q['image_id']):012d}.jpg"
                img_path = img_root / img_name
                if not img_path.exists():
                    img_path = img_root / f"COCO_val2014_{int(q['image_id']):012d}.jpg"
                img = _save_row_image({"image": str(img_path)}, image_dir, f"vqa_{len(rows):05d}")
                if img is None:
                    continue
                rows.append({
                    "id": f"vqa_{len(rows):05d}",
                    "image_path": img,
                    "question": str(q["question"]),
                    "answer": answers[0],
                    "answers": answers,
                    "task_type": "vqa",
                    "source": "vqav2",
                })
    _split_save(_limit(rows, max_samples), out_root, "vqav2", seed, eval_ratio)


# ---------------------------------------------------------------------------
# Flickr30k (images + 5 captions)
# ---------------------------------------------------------------------------
def prepare_flickr30k(root: str | Path, out_root: Path, seed: int, max_samples: int | None,
                      eval_ratio: float) -> None:
    """Flickr30k: 5 captions per image as multi-answers, fixed describe question.

    Expected:
        <root>/results_20130124.token  (official: image_id#N<TAB>caption)
        or <root>/captions.json ({image_path: [captions]})
        <root>/flickr30k_images/*.jpg
    """
    root = Path(root)
    image_dir = ensure_dir(out_root / "flickr30k" / "images")

    # Prefer WhereIsAI/flickr30k-v2 parquet (one image + 5 captions per row).
    parquet_files = sorted(root.rglob("*.parquet"))
    if parquet_files:
        rows: list[dict[str, Any]] = []
        for raw in _iter_parquet_files(parquet_files):
            img_rel = _save_row_image(raw, image_dir, f"f30k_{len(rows):05d}")
            if img_rel is None:
                continue
            caps = [_str_value(c).strip() for c in _as_list(raw.get("caption"))]
            caps = [c for c in caps if c]
            if not caps:
                continue
            rows.append({
                "id": f"f30k_{len(rows):05d}",
                "image_path": img_rel,
                "question": "Describe the image in one sentence.",
                "answer": caps[0],
                "answers": caps,
                "task_type": "caption",
                "source": "flickr30k",
            })
            if max_samples is not None and len(rows) >= max_samples:
                break
        _split_save(_limit(rows, max_samples), out_root, "flickr30k", seed, eval_ratio)
        return

    captions: dict[str, list[str]] = {}
    token_file = root / "results_20130124.token"
    if token_file.exists():
        with open(token_file, "r", encoding="utf-8") as f:
            for line in f:
                if "#" not in line or "\t" not in line:
                    continue
                key, cap = line.split("\t", 1)
                img_id = key.split("#")[0].strip()
                captions.setdefault(img_id, []).append(cap.strip())
    else:
        cap_file = root / "captions.json"
        if not cap_file.exists():
            raise FileNotFoundError(
                f"No Flickr30k caption file found under {root}\n"
                "Download results_20130124.token or provide captions.json"
            )
        with open(cap_file, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for k, v in raw.items():
            captions[Path(str(k)).name] = [str(x) for x in (v if isinstance(v, list) else [v])]

    img_root = root / "flickr30k_images"
    if not img_root.exists():
        img_root = root
    rows: list[dict[str, Any]] = []
    for img_id, caps in captions.items():
        candidates = [img_root / img_id, img_root / f"{img_id}.jpg"]
        img_path = next((p for p in candidates if p.exists()), None)
        if img_path is None:
            continue
        rel = _save_row_image({"image": str(img_path)}, image_dir, f"f30k_{len(rows):05d}")
        if rel is None:
            continue
        rows.append({
            "id": f"f30k_{len(rows):05d}",
            "image_path": rel,
            "question": "Describe the image in one sentence.",
            "answer": caps[0],
            "answers": caps,
            "task_type": "caption",
            "source": "flickr30k",
        })
    _split_save(_limit(rows, max_samples), out_root, "flickr30k", seed, eval_ratio)


# ---------------------------------------------------------------------------
# CIFAR-100 (parquet with embedded images)
# ---------------------------------------------------------------------------
CIFAR_QUESTION = "What is the object in the image?"


def prepare_cifar100(root: str | Path, out_root: Path, seed: int, max_samples: int | None,
                     eval_ratio: float) -> None:
    """CIFAR-100: image + fine_label -> class-name answer, simple recognition question.

    parquet label may be an int index or a string class name; if classnames.txt
    exists it is used for int -> name mapping.
    """
    root = Path(root)
    image_dir = ensure_dir(out_root / "cifar100" / "images")
    id2name: dict[int, str] = {}
    names_file = root / "classnames.txt"
    if names_file.exists():
        with open(names_file, "r", encoding="utf-8") as f:
            id2name = {i: line.strip() for i, line in enumerate(f) if line.strip()}
    else:
        readme = root / "README.md"
        if readme.exists():
            text = readme.read_text(encoding="utf-8", errors="ignore")
            match = re.search(
                r"class_label:\s*\n\s*names:\s*\n((?:\s*'?\d+'?:\s*[^\n]+\n)+)", text
            )
            if match:
                for line in match.group(1).splitlines():
                    key, _, val = line.strip().partition(":")
                    if key.strip("'\" ").isdigit():
                        id2name[int(key.strip("'\" "))] = val.strip().strip("'\"")
        if id2name:
            logger.info("Parsed %d CIFAR-100 class names from README.md", len(id2name))

    rows: list[dict[str, Any]] = []
    for raw in _iter_parquet(root, split=None):
        image_key = "img" if "img" in raw else "image"
        img_rel = _save_row_image(raw, image_dir, f"c100_{len(rows):05d}", image_key=image_key)
        if img_rel is None:
            continue
        label = raw.get("fine_label", raw.get("label"))
        if label is None:
            continue
        try:
            label_int = int(label)
        except (TypeError, ValueError):
            label_int = None
        if label_int is not None and id2name:
            answer = id2name.get(label_int, str(label)).replace("_", " ")
        else:
            answer = str(label).replace("_", " ")
        rows.append({
            "id": f"c100_{len(rows):05d}",
            "image_path": img_rel,
            "question": CIFAR_QUESTION,
            "answer": answer,
            "answers": [answer],
            "task_type": "classification",
            "source": "cifar100",
        })
        if max_samples is not None and len(rows) >= max_samples:
            break
    _split_save(rows, out_root, "cifar100", seed, eval_ratio)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
HANDLERS = {
    "scienceqa": prepare_scienceqa,
    "vqav2": prepare_vqav2,
    "flickr30k": prepare_flickr30k,
    "cifar100": prepare_cifar100,
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert public datasets to unified MICL JSONL")
    ap.add_argument("--dataset", choices=list(HANDLERS) + ["all"], default="all")
    ap.add_argument("--out-root", default=str(DEFAULT_OUTPUT_DIR),
                    help="Output root (default: ./output, relative to this script)")
    ap.add_argument("--root", default=None,
                    help="Override raw dataset root (single dataset mode)")
    ap.add_argument("--max-samples", type=int, default=None, help="Limit samples (smoke test)")
    ap.add_argument("--eval-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_root = Path(args.out_root)
    ensure_dir(out_root)

    targets = list(HANDLERS) if args.dataset == "all" else [args.dataset]
    for name in targets:
        root = args.root or DEFAULT_ROOTS[name]
        logger.info("Processing %s: root=%s", name, root)
        HANDLERS[name](root, out_root, args.seed, args.max_samples, args.eval_ratio)


if __name__ == "__main__":
    main()
