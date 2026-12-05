#!/usr/bin/env python3
"""Prepare the four public multimodal datasets for retrieval-augmented MICL.

One self-contained script handles both raw archives and already-extracted data:

    python prepare_data.py --dataset all --max-samples 32

Accepted inputs
    scienceqa  ScienceQA.zip (problems.json + ScienceQA/<split>/<pid>/image.png)
    vqav2      VQAv2.zip / VQAv2.z01..zNN (official questions/annotations/images)
    flickr30k  Flickr30k.zip / Flickr30k.zip.001..NNN (token + images)
    cifar100   CIFAR-100.zip (cifar-100-python.tar.gz)
    Extracted directories in the layouts documented in README.md also work.

Output
    <out_root>/<dataset>/demos.jsonl
    <out_root>/<dataset>/eval.jsonl
    <out_root>/<dataset>/images/*.png

Every sample follows: id, image_path, question, answer, answers, task_type, source.

Dataset download:
    https://pan.baidu.com/s/1gNz3fIznbEeyzuTriTkSLQ?pwd=nuaa  (code: nuaa)

Dependencies: pip install pandas pyarrow pillow
"""
from __future__ import annotations

import argparse
import bisect
import io
import json
import logging
import pickle
import random
import re
import struct
import tarfile
import zipfile
import zlib
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

# ---------------------------------------------------------------------------
# Paths and logging
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASETS_DIR = PROJECT_ROOT / "datasets"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"

DEFAULT_ROOTS = {
    "scienceqa": DEFAULT_DATASETS_DIR / "ScienceQA",
    "vqav2": DEFAULT_DATASETS_DIR / "VQAv2",
    "flickr30k": DEFAULT_DATASETS_DIR / "Flickr30k",
    "cifar100": DEFAULT_DATASETS_DIR / "CIFAR-100",
}

logger = logging.getLogger("prepare_data")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", "%H:%M:%S"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Generic helpers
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


def _require_pandas() -> Any:
    try:
        import pandas as pd
        return pd
    except ImportError as e:  # pragma: no cover
        raise SystemExit("pandas + pyarrow are required: pip install pandas pyarrow pillow") from e


def _iter_parquet_files(files: list[Path]) -> Iterable[dict[str, Any]]:
    pd = _require_pandas()
    for f in files:
        logger.info("Reading parquet: %s", f)
        for _, row in pd.read_parquet(f).iterrows():
            yield row.to_dict()


def _iter_parquet(root: Path) -> Iterable[dict[str, Any]]:
    files = sorted(root.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {root}")
    yield from _iter_parquet_files(files)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    try:
        return list(value)
    except TypeError:
        return [value]


def _str_value(value: Any) -> str:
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
        try:
            return Image.open(value).convert("RGB")
        except Exception:  # noqa: BLE001
            return None
    return None


def _save_image(data: Any, image_dir: Path, sample_id: str) -> str | None:
    img = _image_from_value(data)
    if img is None:
        return None
    img.save(image_dir / f"{sample_id}.png")
    return f"images/{sample_id}.png"


def _split_save(rows: list[dict[str, Any]], out_root: Path, name: str,
                seed: int, eval_ratio: float) -> None:
    rng = random.Random(seed)
    rows = list(rows)
    rng.shuffle(rows)
    n_eval = max(1, int(len(rows) * eval_ratio)) if rows else 0
    eval_rows, demo_rows = rows[:n_eval], rows[n_eval:]
    write_jsonl(out_root / name / "demos.jsonl", demo_rows)
    write_jsonl(out_root / name / "eval.jsonl", eval_rows)
    logger.info("%s split done: demo=%d, eval=%d -> %s",
                name, len(demo_rows), len(eval_rows), out_root / name)


def _limit(rows: list[dict[str, Any]], max_samples: int | None) -> list[dict[str, Any]]:
    if max_samples is None or len(rows) <= max_samples:
        return rows
    return rows[:max_samples]


# ---------------------------------------------------------------------------
# Raw ZIP access, including multi-volume (split) ZIP archives
# ---------------------------------------------------------------------------
def _discover_volumes(root: str | Path) -> list[Path] | None:
    root = Path(root)
    if not root.is_dir():
        return None
    for z in sorted(root.glob("*.zip")):
        parts = sorted(root.glob(f"{z.stem}.z[0-9][0-9]"))
        if parts:
            return parts + [z]
    parts = sorted(root.glob("*.zip.*[0-9]"))
    if parts:
        return parts
    zips = sorted(root.glob("*.zip"))
    return [zips[0]] if zips else None


class _VolumeReader(io.RawIOBase):
    """Treat ordered ZIP volumes as one contiguous byte stream."""

    def __init__(self, paths: list[Path]):
        self.paths = paths
        self.sizes = [p.stat().st_size for p in paths]
        self.starts: list[int] = []
        total = 0
        for size in self.sizes:
            self.starts.append(total)
            total += size
        self.length = total
        self.pos = 0
        self.handles: dict[int, io.BufferedReader] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.length + offset
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.length - self.pos
        out = bytearray()
        while len(out) < size:
            buf = bytearray(size - len(out))
            n = self.readinto(buf)
            if not n:
                break
            out.extend(buf[:n])
        return bytes(out)

    def readinto(self, b) -> int:
        if self.pos >= self.length:
            return 0
        idx = bisect.bisect_right(self.starts, self.pos) - 1
        local = self.pos - self.starts[idx]
        handle = self.handles.setdefault(idx, open(self.paths[idx], "rb"))
        handle.seek(local)
        want = min(len(b), self.sizes[idx] - local)
        data = handle.read(want)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)

    def close(self) -> None:
        for handle in self.handles.values():
            handle.close()
        self.handles.clear()
        super().close()


class _SingleDiskReader(io.RawIOBase):
    """Patch ZIP64 end records so Python accepts a split archive as one disk."""

    def __init__(self, base: _VolumeReader):
        self.base = base
        self.tail_size = min(1 << 20, base.length)
        self.tail_start = base.length - self.tail_size
        base.seek(self.tail_start)
        self.tail = bytearray(base.read(self.tail_size))

        eocd = self.tail.rfind(b"PK\x05\x06")
        if eocd < 0:
            raise zipfile.BadZipFile("end-of-central-directory record not found")
        self.tail[eocd + 4:eocd + 8] = b"\x00\x00\x00\x00"
        self.tail[eocd + 8:eocd + 10] = self.tail[eocd + 10:eocd + 12]

        locator = self.tail.rfind(b"PK\x06\x07")
        if locator >= 0:
            self.tail[locator + 4:locator + 8] = b"\x00\x00\x00\x00"
            self.tail[locator + 16:locator + 20] = (1).to_bytes(4, "little")
        z64 = self.tail.rfind(b"PK\x06\x06")
        if z64 >= 0:
            self.tail[z64 + 16:z64 + 24] = b"\x00" * 8
            total = bytes(self.tail[z64 + 32:z64 + 40])
            self.tail[z64 + 24:z64 + 32] = total
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.base.length + offset
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.base.length - self.pos
        out = bytearray()
        while len(out) < size:
            buf = bytearray(size - len(out))
            n = self.readinto(buf)
            if not n:
                break
            out.extend(buf[:n])
        return bytes(out)

    def readinto(self, b) -> int:
        if self.pos >= self.base.length:
            return 0
        if self.pos >= self.tail_start:
            chunk = bytes(self.tail[self.pos - self.tail_start:][:len(b)])
            b[:len(chunk)] = chunk
            self.pos += len(chunk)
            return len(chunk)
        self.base.seek(self.pos)
        data = self.base.read(min(len(b), self.tail_start - self.pos))
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)

    def close(self) -> None:
        self.base.close()
        super().close()


class Archive:
    """Read individual members from a plain or multi-volume ZIP archive."""

    def __init__(self, root: str | Path):
        volumes = _discover_volumes(root)
        if not volumes:
            raise FileNotFoundError(f"No ZIP archive found under {root}")
        self.volumes = volumes
        self.reader = _SingleDiskReader(_VolumeReader(volumes))
        self.zf = zipfile.ZipFile(self.reader)
        self.names = self.zf.namelist()
        self.sizes = self.reader.base.sizes
        logger.info("Opened archive: %s (%d volumes, %d entries)",
                    volumes[0].name, len(volumes), len(self.names))

    def find(self, needle: str) -> str | None:
        key = needle.lower()
        return next((n for n in self.names if key in n.lower()), None)

    def find_all(self, needle: str) -> list[str]:
        key = needle.lower()
        return [n for n in self.names if key in n.lower()]

    def read(self, name: str) -> bytes:
        """Read one member, correcting disk-relative local-header offsets."""
        info = self.zf.getinfo(name)
        concat = sum(self.sizes[:-1])
        disk_start = sum(self.sizes[:info.volume])
        # Some archives expose global offsets, others disk-relative ones.
        candidates = [info.header_offset, info.header_offset - concat + disk_start]
        offset = None
        for candidate in candidates:
            if candidate < 0:
                continue
            self.reader.seek(candidate)
            if self.reader.read(4) == b"PK\x03\x04":
                offset = candidate
                break
        if offset is None:
            raise zipfile.BadZipFile(f"bad local header for {name}: {candidates}")
        self.reader.seek(offset)
        header = self.reader.read(30)
        if len(header) != 30:
            raise zipfile.BadZipFile(f"short local header for {name}")
        name_len, extra_len = struct.unpack("<HH", header[26:30])
        self.reader.seek(offset + 30 + name_len + extra_len)
        raw = self.reader.read(info.compress_size)
        if len(raw) != info.compress_size:
            raise zipfile.BadZipFile(f"short member: {name}")
        if info.compress_type == zipfile.ZIP_STORED:
            return raw
        if info.compress_type == zipfile.ZIP_DEFLATED:
            return zlib.decompress(raw, -15)
        raise RuntimeError(f"unsupported compression: {info.compress_type}")

    def close(self) -> None:
        self.zf.close()
        self.reader.close()


# ---------------------------------------------------------------------------
# ScienceQA
# ---------------------------------------------------------------------------
def _scienceqa_choices(problem: dict[str, Any]) -> tuple[str, str]:
    choices = [_str_value(c) for c in _as_list(problem.get("choices"))]
    try:
        index = int(problem.get("answer"))
        answer = choices[index] if 0 <= index < len(choices) else str(index)
    except (TypeError, ValueError):
        answer = str(problem.get("answer"))
    question = str(problem.get("question") or "")
    hint = str(problem.get("hint") or "").strip()
    if hint:
        question = f"Context: {hint}\n{question}"
    if choices:
        options = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(choices))
        question = f"{question}\nOptions:\n{options}\nAnswer with the option text."
    return question, answer


def _prepare_scienceqa_archive(arc: Archive, image_dir: Path,
                               max_samples: int | None) -> list[dict[str, Any]]:
    name = arc.find("scienceqa/problems.json")
    if not name:
        raise FileNotFoundError("ScienceQA problems.json not found in archive")
    problems = json.loads(arc.read(name).decode("utf-8"))
    rows: list[dict[str, Any]] = []
    for pid, problem in problems.items():
        split = str(problem.get("split") or "train")
        image_file = str(problem.get("image") or "image.png")
        member = f"ScienceQA/{split}/{pid}/{image_file}"
        if member not in arc.names:
            candidate = arc.find(f"{split}/{pid}/{image_file}")
            if candidate is None:
                continue
            member = candidate
        question, answer = _scienceqa_choices(problem)
        rel = _save_image(arc.read(member), image_dir, f"sqa_{len(rows):05d}")
        if rel is None:
            continue
        rows.append({
            "id": f"sqa_{len(rows):05d}",
            "image_path": rel,
            "question": question,
            "answer": answer,
            "answers": [answer],
            "task_type": str(problem.get("subject") or problem.get("topic") or "scienceqa"),
            "source": "scienceqa",
            "split": split,
        })
        if max_samples is not None and len(rows) >= max_samples:
            break
    return rows


def prepare_scienceqa(source: str | Path | Archive, out_root: Path, seed: int,
                      max_samples: int | None, eval_ratio: float) -> None:
    image_dir = ensure_dir(out_root / "scienceqa" / "images")
    if isinstance(source, Archive):
        rows = _prepare_scienceqa_archive(source, image_dir, max_samples)
    else:
        root = Path(source)
        files = sorted(root.rglob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No ScienceQA parquet files found under {root}")
        rows = []
        for split in ("train", "validation", "test"):
            split_files = [f for f in files if any(k in str(f).lower() for k in (split, {
                "train": "train", "validation": "val", "test": "test"}[split]))]
            if not split_files:
                continue
            for raw in _iter_parquet_files(split_files):
                rel = _save_image(raw, image_dir, f"sqa_{len(rows):05d}")
                if rel is None:
                    continue
                choices = [_str_value(c) for c in _as_list(raw.get("choices"))]
                try:
                    idx = int(raw.get("answer"))
                    answer = choices[idx] if 0 <= idx < len(choices) else str(idx)
                except (TypeError, ValueError):
                    answer = str(raw.get("answer"))
                question = str(raw.get("question") or "")
                hint = str(raw.get("hint") or "").strip()
                if hint:
                    question = f"Context: {hint}\n{question}"
                if choices:
                    options = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(choices))
                    question = f"{question}\nOptions:\n{options}\nAnswer with the option text."
                rows.append({
                    "id": f"sqa_{len(rows):05d}", "image_path": rel, "question": question,
                    "answer": answer, "answers": [answer],
                    "task_type": str(raw.get("subject") or raw.get("topic") or "scienceqa"),
                    "source": "scienceqa", "split": split,
                })
                if max_samples is not None and len(rows) >= max_samples:
                    break
            if max_samples is not None and len(rows) >= max_samples:
                break
    _split_save(_limit(rows, max_samples), out_root, "scienceqa", seed, eval_ratio)


# ---------------------------------------------------------------------------
# VQAv2
# ---------------------------------------------------------------------------
_ANSWER_RE = re.compile(
    r'\{"question_type".*?"answers":\s*(\[.*?\]),\s*"image_id":\s*\d+,'
    r'\s*"answer_type":\s*"[^"]+",\s*"question_id":\s*(\d+)\}', re.S
)


def _vqa_answers(text: str, wanted: set[int]) -> dict[int, list[str]]:
    found: dict[int, list[str]] = {}
    for match in _ANSWER_RE.finditer(text):
        qid = int(match.group(2))
        if qid not in wanted:
            continue
        answers = json.loads(match.group(1))
        texts = [str(a["answer"]) for a in answers if a.get("answer")]
        if texts:
            found[qid] = texts
        if len(found) == len(wanted):
            break
    return found


def _prepare_vqav2_archive(arc: Archive, image_dir: Path,
                           max_samples: int | None) -> list[dict[str, Any]]:
    q_name = arc.find("val2014_questions.json") or arc.find("train2014_questions.json")
    a_name = arc.find("val2014_annotations.json") or arc.find("train2014_annotations.json")
    if not q_name or not a_name:
        raise FileNotFoundError("VQAv2 questions/annotations JSON not found in archive")
    questions = json.loads(arc.read(q_name).decode("utf-8"))["questions"]
    prefix = "COCO_val2014_" if "val" in q_name else "COCO_train2014_"
    image_by_name = {
        Path(n).name: n for n in arc.names
        if "/images_val/" in n and n.endswith(".jpg") or "/images_train/" in n and n.endswith(".jpg")
    }
    wanted_questions: list[tuple[dict[str, Any], str]] = []
    cap = (max_samples * 4) if max_samples else 400
    for q in questions:
        image_name = f"{prefix}{int(q['image_id']):012d}.jpg"
        if image_name in image_by_name:
            wanted_questions.append((q, image_name))
        if len(wanted_questions) >= cap:
            break
    answers = _vqa_answers(arc.read(a_name).decode("utf-8"),
                           {int(q["question_id"]) for q, _ in wanted_questions})
    rows: list[dict[str, Any]] = []
    for q, image_name in wanted_questions:
        texts = answers.get(int(q["question_id"]))
        if not texts:
            continue
        rel = _save_image(arc.read(image_by_name[image_name]), image_dir, f"vqa_{len(rows):05d}")
        if rel is None:
            continue
        rows.append({
            "id": f"vqa_{len(rows):05d}", "image_path": rel,
            "question": str(q["question"]), "answer": texts[0], "answers": texts,
            "task_type": "vqa", "source": "vqav2",
        })
        if max_samples is not None and len(rows) >= max_samples:
            break
    return rows


def _prepare_vqav2_files(root: Path, image_dir: Path,
                         max_samples: int | None) -> list[dict[str, Any]]:
    parquet_files = sorted(root.rglob("*.parquet"))
    if parquet_files:
        rows: list[dict[str, Any]] = []
        for raw in _iter_parquet_files(parquet_files):
            rel = _save_image(raw, image_dir, f"vqa_{len(rows):05d}")
            if rel is None:
                continue
            texts = []
            for item in _as_list(raw.get("answers")):
                text = item.get("answer") if isinstance(item, dict) else item
                if text is not None and str(text).strip():
                    texts.append(str(text).strip())
            if not texts and raw.get("multiple_choice_answer"):
                texts = [str(raw["multiple_choice_answer"])]
            if not texts:
                continue
            rows.append({
                "id": f"vqa_{len(rows):05d}", "image_path": rel,
                "question": str(raw.get("question") or ""), "answer": texts[0],
                "answers": texts, "task_type": str(raw.get("answer_type") or "vqa"),
                "source": "vqav2",
            })
            if max_samples is not None and len(rows) >= max_samples:
                break
        return rows

    merged = root / "vqa_v2.json"
    if merged.exists():
        content = merged.read_text(encoding="utf-8").strip()
        data = json.loads(content) if content.startswith("[") else [
            json.loads(line) for line in content.splitlines() if line.strip()]
        rows = []
        for i, item in enumerate(data):
            rel = _save_image(item.get("image_path") or item.get("image"),
                              image_dir, f"vqa_{i:05d}")
            if rel is None:
                continue
            texts = item.get("answers") or [item.get("answer", "")]
            rows.append({
                "id": f"vqa_{i:05d}", "image_path": rel,
                "question": str(item.get("question", "")), "answer": str(texts[0]),
                "answers": [str(t) for t in texts], "task_type": "vqa", "source": "vqav2",
            })
        return rows

    q_files = sorted((root / "questions").glob("*questions*.json")) or sorted(root.glob("*questions*.json"))
    a_files = sorted((root / "annotations").glob("*annotations*.json")) or sorted(root.glob("*answers*.json"))
    if not q_files:
        raise FileNotFoundError(f"No VQAv2 questions JSON found under {root}")
    qid_to_answers: dict[int, list[str]] = {}
    for af in a_files:
        with open(af, "r", encoding="utf-8") as f:
            ann = json.load(f)
        for a in ann.get("annotations", []):
            texts = [str(x["answer"]) for x in a.get("answers", []) if x.get("answer")]
            if texts:
                qid_to_answers[int(a["question_id"])] = texts
    rows = []
    for qf in q_files:
        with open(qf, "r", encoding="utf-8") as f:
            qs = json.load(f)
        for q in qs.get("questions", []):
            texts = qid_to_answers.get(int(q["question_id"]))
            if not texts:
                continue
            image_name = q.get("image_name") or f"COCO_train2014_{int(q['image_id']):012d}.jpg"
            img_path = root / "images" / image_name
            if not img_path.exists():
                img_path = root / "images" / f"COCO_val2014_{int(q['image_id']):012d}.jpg"
            rel = _save_image(str(img_path), image_dir, f"vqa_{len(rows):05d}")
            if rel is None:
                continue
            rows.append({
                "id": f"vqa_{len(rows):05d}", "image_path": rel,
                "question": str(q["question"]), "answer": texts[0], "answers": texts,
                "task_type": "vqa", "source": "vqav2",
            })
            if max_samples is not None and len(rows) >= max_samples:
                break
    return rows


def prepare_vqav2(source: str | Path | Archive, out_root: Path, seed: int,
                  max_samples: int | None, eval_ratio: float) -> None:
    image_dir = ensure_dir(out_root / "vqav2" / "images")
    rows = (_prepare_vqav2_archive(source, image_dir, max_samples)
            if isinstance(source, Archive)
            else _prepare_vqav2_files(Path(source), image_dir, max_samples))
    _split_save(_limit(rows, max_samples), out_root, "vqav2", seed, eval_ratio)


# ---------------------------------------------------------------------------
# Flickr30k
# ---------------------------------------------------------------------------
def _flickr_rows(captions: dict[str, list[str]], image_dir: Path,
                 read_image: Any, max_samples: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for image_id, caps in captions.items():
        data = read_image(image_id)
        if data is None:
            continue
        rel = _save_image(data, image_dir, f"f30k_{len(rows):05d}")
        if rel is None:
            continue
        rows.append({
            "id": f"f30k_{len(rows):05d}", "image_path": rel,
            "question": "Describe the image in one sentence.",
            "answer": caps[0], "answers": caps, "task_type": "caption", "source": "flickr30k",
        })
        if max_samples is not None and len(rows) >= max_samples:
            break
    return rows


def _prepare_flickr30k_archive(arc: Archive, image_dir: Path,
                               max_samples: int | None) -> list[dict[str, Any]]:
    token = arc.find("results_20130124.token")
    if not token:
        raise FileNotFoundError("Flickr30k captions token file not found in archive")
    captions: dict[str, list[str]] = {}
    for line in arc.read(token).decode("utf-8").splitlines():
        if "#" not in line or "\t" not in line:
            continue
        key, caption = line.split("\t", 1)
        captions.setdefault(key.split("#")[0].strip(), []).append(caption.strip())
    images = {Path(n).name: n for n in arc.names if "/images/" in n and n.endswith(".jpg")}

    def read_image(image_id: str) -> bytes | None:
        member = images.get(image_id) or images.get(f"{image_id}.jpg")
        return arc.read(member) if member else None

    return _flickr_rows(captions, image_dir, read_image, max_samples)


def _prepare_flickr30k_files(root: Path, image_dir: Path,
                             max_samples: int | None) -> list[dict[str, Any]]:
    parquet_files = sorted(root.rglob("*.parquet"))
    if parquet_files:
        rows: list[dict[str, Any]] = []
        for raw in _iter_parquet_files(parquet_files):
            rel = _save_image(raw, image_dir, f"f30k_{len(rows):05d}")
            if rel is None:
                continue
            caps = [_str_value(c).strip() for c in _as_list(raw.get("caption"))]
            caps = [c for c in caps if c]
            if not caps:
                continue
            rows.append({
                "id": f"f30k_{len(rows):05d}", "image_path": rel,
                "question": "Describe the image in one sentence.",
                "answer": caps[0], "answers": caps, "task_type": "caption", "source": "flickr30k",
            })
            if max_samples is not None and len(rows) >= max_samples:
                break
        return rows

    token_file = root / "results_20130124.token"
    captions: dict[str, list[str]] = {}
    if token_file.exists():
        for line in token_file.read_text(encoding="utf-8").splitlines():
            if "#" not in line or "\t" not in line:
                continue
            key, caption = line.split("\t", 1)
            captions.setdefault(key.split("#")[0].strip(), []).append(caption.strip())
    else:
        cap_file = root / "captions.json"
        if not cap_file.exists():
            raise FileNotFoundError(f"No Flickr30k captions found under {root}")
        for k, v in json.loads(cap_file.read_text(encoding="utf-8")).items():
            captions[Path(str(k)).name] = [str(x) for x in (v if isinstance(v, list) else [v])]
    img_root = root / "flickr30k_images"
    if not img_root.exists():
        img_root = root

    def read_image(image_id: str) -> str | None:
        for candidate in (img_root / image_id, img_root / f"{image_id}.jpg"):
            if candidate.exists():
                return str(candidate)
        return None

    return _flickr_rows(captions, image_dir, read_image, max_samples)


def prepare_flickr30k(source: str | Path | Archive, out_root: Path, seed: int,
                      max_samples: int | None, eval_ratio: float) -> None:
    image_dir = ensure_dir(out_root / "flickr30k" / "images")
    rows = (_prepare_flickr30k_archive(source, image_dir, max_samples)
            if isinstance(source, Archive)
            else _prepare_flickr30k_files(Path(source), image_dir, max_samples))
    _split_save(_limit(rows, max_samples), out_root, "flickr30k", seed, eval_ratio)


# ---------------------------------------------------------------------------
# CIFAR-100
# ---------------------------------------------------------------------------
CIFAR_QUESTION = "What is the object in the image?"


def _dict_get(d: dict[Any, Any], key: str) -> Any:
    return d.get(key, d.get(key.encode("ascii")))


def _cifar_rows(data: dict[Any, Any], meta: dict[Any, Any], image_dir: Path,
                offset: int, max_samples: int | None) -> list[dict[str, Any]]:
    raw_names = _dict_get(meta, "fine_label_names") or []
    names = [n.decode("utf-8", "replace") if isinstance(n, bytes) else str(n) for n in raw_names]
    rows: list[dict[str, Any]] = []
    pixels = _dict_get(data, "data")
    for i, label in enumerate(_dict_get(data, "fine_labels")):
        answer = names[int(label)].replace("_", " ") if names and int(label) < len(names) else str(label)
        arr = pixels[i].reshape(3, 32, 32).transpose(1, 2, 0)
        rel = _save_image(Image.fromarray(arr), image_dir, f"c100_{offset + len(rows):05d}")
        if rel is None:
            continue
        rows.append({
            "id": f"c100_{offset + len(rows):05d}", "image_path": rel,
            "question": CIFAR_QUESTION, "answer": answer, "answers": [answer],
            "task_type": "classification", "source": "cifar100",
        })
        if max_samples is not None and len(rows) >= max_samples:
            break
    return rows


def _prepare_cifar100_archive(arc: Archive, image_dir: Path,
                              max_samples: int | None) -> list[dict[str, Any]]:
    member = arc.find("cifar-100-python.tar.gz")
    if not member:
        raise FileNotFoundError("cifar-100-python.tar.gz not found in archive")
    blob = arc.read(member)
    rows: list[dict[str, Any]] = []
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        def load(name: str) -> dict[bytes, Any]:
            handle = next(h for h in tar.getmembers() if h.name.endswith(f"/{name}"))
            stream = tar.extractfile(handle)
            return pickle.loads(stream.read(), encoding="latin1")

        meta = load("meta")
        for split in ("train", "test"):
            rows.extend(_cifar_rows(load(split), meta, image_dir, len(rows), max_samples))
            if max_samples is not None and len(rows) >= max_samples:
                break
    return rows


def _prepare_cifar100_files(root: Path, image_dir: Path,
                            max_samples: int | None) -> list[dict[str, Any]]:
    parquet_files = sorted(root.rglob("*.parquet"))
    if not parquet_files:
        tarball = next((p for p in root.rglob("cifar-100-python.tar.gz")), None)
        if tarball is None:
            raise FileNotFoundError(f"No CIFAR-100 parquet or tarball found under {root}")
        with tarfile.open(tarball, "r:gz") as tar:
            def load(name: str) -> dict[bytes, Any]:
                handle = next(h for h in tar.getmembers() if h.name.endswith(f"/{name}"))
                return pickle.loads(tar.extractfile(handle).read(), encoding="latin1")
            meta = load("meta")
            rows: list[dict[str, Any]] = []
            for split in ("train", "test"):
                rows.extend(_cifar_rows(load(split), meta, image_dir, len(rows), max_samples))
                if max_samples is not None and len(rows) >= max_samples:
                    break
            return rows
    id2name: dict[int, str] = {}
    names_file = root / "classnames.txt"
    if names_file.exists():
        id2name = {i: line.strip() for i, line in enumerate(
            names_file.read_text(encoding="utf-8").splitlines()) if line.strip()}
    rows = []
    for raw in _iter_parquet(root):
        rel = _save_image(raw, image_dir, f"c100_{len(rows):05d}",
                          "img" if "img" in raw else "image")
        if rel is None:
            continue
        label = raw.get("fine_label", raw.get("label"))
        if label is None:
            continue
        try:
            answer = id2name.get(int(label), str(label))
        except (TypeError, ValueError):
            answer = str(label)
        answer = answer.replace("_", " ")
        rows.append({
            "id": f"c100_{len(rows):05d}", "image_path": rel,
            "question": CIFAR_QUESTION, "answer": answer, "answers": [answer],
            "task_type": "classification", "source": "cifar100",
        })
        if max_samples is not None and len(rows) >= max_samples:
            break
    return rows


def prepare_cifar100(source: str | Path | Archive, out_root: Path, seed: int,
                     max_samples: int | None, eval_ratio: float) -> None:
    image_dir = ensure_dir(out_root / "cifar100" / "images")
    rows = (_prepare_cifar100_archive(source, image_dir, max_samples)
            if isinstance(source, Archive)
            else _prepare_cifar100_files(Path(source), image_dir, max_samples))
    _split_save(_limit(rows, max_samples), out_root, "cifar100", seed, eval_ratio)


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
    ap = argparse.ArgumentParser(description="Prepare public datasets for MICL (JSONL + PNG)")
    ap.add_argument("--dataset", choices=list(HANDLERS) + ["all"], default="all")
    ap.add_argument("--out-root", default=str(DEFAULT_OUTPUT_DIR),
                    help="Output root (default: ./output, relative to this script)")
    ap.add_argument("--root", default=None, help="Override raw dataset root (single dataset mode)")
    ap.add_argument("--max-samples", type=int, default=None, help="Limit samples (smoke test)")
    ap.add_argument("--eval-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-archive", action="store_true",
                    help="Only read extracted files; ignore ZIP archives")
    args = ap.parse_args()

    out_root = ensure_dir(args.out_root)
    targets = list(HANDLERS) if args.dataset == "all" else [args.dataset]
    for name in targets:
        root = Path(args.root) if args.root else DEFAULT_ROOTS[name]
        archive = None if args.no_archive else (
            Archive(root) if _discover_volumes(root) else None)
        source: str | Path | Archive = archive if archive is not None else root
        logger.info("Processing %s from %s", name, "archive" if archive else root)
        try:
            HANDLERS[name](source, out_root, args.seed, args.max_samples, args.eval_ratio)
        finally:
            if archive is not None:
                archive.close()


if __name__ == "__main__":
    main()
