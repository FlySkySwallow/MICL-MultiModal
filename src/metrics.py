"""Task-aware answer scoring for the four locked benchmarks.

Critical design point: the four datasets CANNOT share one exact-match metric.
- cifar100   : class name, strings like "house" / "sea" -> exact-match (normalized)
- scienceqa  : option text (question lists "Options:\nA. ...\nB. ...") -> exact-match
- vqav2      : short free-form answer, multiple references -> normalized exact-match, any hit
- flickr30k  : generative caption -> CIDEr (n-gram TF-IDF cosine, NOT exact-match)

This module is pure Python (no torch) so it can be unit-tested without loading
the 7B model.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any

from src.cider import CIDErContext


def norm(text: str) -> str:
    """Normalize a short answer: lowercase, strip articles/punctuation/whitespace."""
    text = str(text).strip().lower()
    text = text.replace("\u2019", "'")
    # Remove leading article
    text = re.sub(r"^(a|an|the)\s+", "", text)
    # Drop punctuation (keep internal spaces)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# Prediction extraction: pull the answer out of a possibly verbose model output
# ---------------------------------------------------------------------------
def extract_pred(pred: str, dataset: str, question: str = "") -> str:
    """Extract a comparable prediction string from raw model output."""
    raw = pred.strip()
    if not raw:
        return ""
    # Take only the first line if the model rambles
    first = raw.splitlines()[0].strip()

    if dataset == "scienceqa":
        # Model commonly emits "B. <option text>" or just "B".
        # Only strip a leading letter when it is a real option marker:
        # followed by . ) or a separator, or a standalone single letter.
        # Never strip when the option text itself starts with A/B/C/D
        # (e.g. gold "Canada goose" must not become "anada goose").
        m = re.match(r"^\s*(?:answer\s*(?:is|:)?\s*)?[\(\[]?([A-Da-d])[\)\].,:\-]\s*(.*)$", first, flags=re.I)
        if m:
            letter, rest = m.group(1).upper(), m.group(2).strip()
            if rest:
                return rest  # "B. a sea turtle..." -> "a sea turtle..."
            opt = _option_text(question, letter)
            return opt if opt else letter
        standalone = re.fullmatch(r"\s*(?:answer\s*(?:is|:)?\s*)?[\(\[]?([A-Da-d])[\)\].]?\s*", first, flags=re.I)
        if standalone:
            letter = standalone.group(1).upper()
            opt = _option_text(question, letter)
            return opt if opt else letter
        return first

    if dataset == "vqav2":
        # Strip answer prefixes, then collapse leading yes/no clauses such as
        # "No, it's not midday." -> "no" (VQA references are yes/no/number/
        # short phrase; a full sentence would never exact-match).
        s = re.sub(r"^(?:answer\s*(?:is|:)?|the answer is)\s*", "", first, flags=re.I).strip()
        m = re.match(r"^(yes|no)\b[\s,.!:]*(?:.*)$", s, flags=re.I)
        if m and len(s) > 3:
            return m.group(1).lower()
        return s

    if dataset == "cifar100":
        # Keep the full first sentence; scoring below checks class-name
        # containment (models tend to answer "The image shows a lion's head").
        return re.sub(r"^(?:answer\s*(?:is|:)?\s*)?", "", first, flags=re.I).strip()

    # flickr30k: keep the whole first line as the caption
    return first


def _option_text(question: str, letter: str) -> str | None:
    """Map option letter to its text from a question containing 'A. xxx\nB. yyy'."""
    m = re.search(rf"(?:^|\n)\s*{re.escape(letter)}\.\s*(.+?)(?=\n\s*[A-D]\.|\nAnswer|$)", question, flags=re.S)
    return m.group(1).strip() if m else None


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score_sample(
    record: dict[str, Any],
    pred_raw: str,
    dataset: str,
    cider_ctx: CIDErContext | None = None,
) -> dict[str, Any]:
    """Score one prediction. Returns extracted/score/metric/binary/extra.

    ``cider_ctx`` is required for flickr30k. It is built once per evaluation
    corpus from all reference captions, so the IDF weights are shared across
    every sample (standard CIDEr practice).
    """
    answers = record.get("answers") or [record.get("answer", "")]
    answers = [str(a) for a in answers if str(a).strip()]
    gold = str(record.get("answer", ""))
    image_path = record.get("image_abs") or record.get("image_path", "")
    extracted = extract_pred(pred_raw, dataset, record.get("question", ""))
    out: dict[str, Any] = {
        "extracted": extracted,
        "gold": gold,
        "pred_raw": pred_raw.strip(),
        "metric": "",
        "binary": True,
        "correct": False,
        "score": 0.0,
        "image_path": image_path,
    }

    if dataset == "flickr30k":
        if cider_ctx is None:
            raise RuntimeError(
                "Flickr30k requires a CIDErContext built from the evaluation "
                "references; pass it as the 4th argument to score_sample()."
            )
        score = cider_ctx.score(extracted, answers)
        out.update(
            metric="cider",
            score=round(score, 4),
            binary=False,
            correct=None,  # continuous metric: no binary decision
        )
        return out

    # scienceqa / vqav2: normalized exact-match
    if dataset in ("scienceqa", "vqav2"):
        ex = norm(extracted)
        golds = [norm(a) for a in answers]
        out["metric"] = "exact_match"
        out["correct"] = bool(ex and ex in golds)
        out["score"] = 1.0 if out["correct"] else 0.0
        return out

    # cifar100: class name containment as whole word(s) inside a descriptive answer.
    # "The image shows a lion's head" should count for gold "lion".
    # "bell pepper" -> gold "sweet pepper" stays wrong (synonym, counted as error).
    pred_tokens = set(re.findall(r"[a-z0-9]+", norm(extracted)))
    best = 0.0
    for a in answers:
        gt_tokens = [t for t in norm(a).split() if t]
        if not gt_tokens:
            continue
        hit = sum(1 for t in gt_tokens if t in pred_tokens)
        best = max(best, hit / len(gt_tokens))
    out["metric"] = "class_token_recall"
    out["threshold"] = 1.0
    out["score"] = round(best, 4)
    out["correct"] = bool(best >= 1.0)  # all class-name tokens present
    return out


def summarize(results: list[dict[str, Any]], mode: str, dataset: str, top_k: int) -> dict[str, Any]:
    """Aggregate per-sample results; continuous metrics report mean score."""
    n = len(results)
    binary_results = [r for r in results if r.get("binary", True)]
    correct = sum(1 for r in binary_results if r.get("correct"))
    mean_score = sum(float(r.get("score", 0.0)) for r in results) / n if n else 0.0
    is_binary = bool(binary_results)
    primary = (correct / len(binary_results)) if is_binary and binary_results else mean_score
    metrics = Counter(r.get("metric", "") for r in results)
    return {
        "mode": mode,
        "dataset": dataset,
        "top_k": top_k,
        "num_samples": n,
        "metric": metrics.most_common(1)[0][0] if metrics else "",
        "metric_kind": "binary" if is_binary else "continuous",
        "mean_score": round(mean_score, 4),
        "accuracy": round(primary, 4),
        "correct": correct if is_binary else None,
        "empty_predictions": sum(1 for r in results if not r.get("extracted")),
        "per_sample": results,
    }
