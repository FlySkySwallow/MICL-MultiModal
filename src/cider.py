"""CIDEr caption scoring without external NLP/Java dependencies.

This implements the core CIDEr definition (Vedantam et al., 2015):

    CIDEr(c, S) = (1/4) * sum_{n=1..4} mean_j cos( g_n(c), g_n(s_j) )

where ``g_n`` is a TF-IDF weighted n-gram vector (n-grams of length n) and the
IDF weights are estimated once over the evaluation corpus. Each reference
caption contributes one cosine; the similarities are averaged over references
(standard CIDEr), not max-pooled.

Differences from the official ``pycocoevalcap`` implementation:
    - No PTBTokenizer (would require Java / Stanford CoreNLP). A small
      lowercase + contraction-splitting tokenizer is used instead.
    - Document frequency is counted per image (an n-gram present in any of
      the references of an image counts once for that image), which matches
      the "document = image" formulation in the paper.

The module is pure Python (stdlib only) and can be unit-tested without torch.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Sequence

# Split common English contractions into PTB-like pieces: "can't" -> "ca n't".
_CONTRACTION_RE = re.compile(r"([a-z])('s|'re|'m|'d|'ll|n't)\b")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text: str) -> list[str]:
    """Lowercase, split contractions, keep alphanumeric tokens."""
    s = str(text).lower().replace("\u2019", "'")
    s = _CONTRACTION_RE.sub(r"\1 \2", s)
    out: list[str] = []
    for tok in _TOKEN_RE.findall(s):
        tok = tok.strip("'")
        if tok:
            out.append(tok)
    return out


def _ngrams(tokens: Sequence[str], n: int) -> list[tuple[str, ...]]:
    if n <= 0 or len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


class CIDErContext:
    """Corpus-level IDF table shared by every sample in one evaluation run."""

    def __init__(self, references: Sequence[Sequence[str]], max_n: int = 4) -> None:
        self.max_n = max_n
        groups = [[tokenize(r) for r in refs] for refs in references]
        self.num_images = len(groups)
        counts: list[Counter[tuple[str, ...]]] = [Counter() for _ in range(max_n + 1)]

        for group in groups:
            for n in range(1, max_n + 1):
                seen: set[tuple[str, ...]] = set()
                for tokens in group:
                    seen.update(_ngrams(tokens, n))
                counts[n].update(seen)  # one image contributes each n-gram once

        self._idf: list[dict[tuple[str, ...], float]] = [{} for _ in range(max_n + 1)]
        if self.num_images == 0:
            return
        for n in range(1, max_n + 1):
            self._idf[n] = {
                gram: math.log(self.num_images / df) for gram, df in counts[n].items()
            }

    def score(self, candidate: str, references: Sequence[str]) -> float:
        """CIDEr for one candidate against its reference captions (0-1)."""
        if not references:
            return 0.0
        c_tokens = tokenize(candidate)
        r_tokens = [tokenize(r) for r in references]

        total = 0.0
        used = 0
        for n in range(1, self.max_n + 1):
            cgrams = Counter(_ngrams(c_tokens, n))
            rgrams_list = [Counter(_ngrams(t, n)) for t in r_tokens]

            vocab: set[tuple[str, ...]] = set(cgrams)
            for rg in rgrams_list:
                vocab |= set(rg)
            if not vocab:
                continue

            idf = self._idf[n]
            cvec = [cgrams.get(g, 0) * idf.get(g, 0.0) for g in vocab]
            cnorm = math.sqrt(sum(v * v for v in cvec))
            if cnorm == 0.0:
                used += 1
                continue

            sims: list[float] = []
            for rg in rgrams_list:
                rvec = [rg.get(g, 0) * idf.get(g, 0.0) for g in vocab]
                rnorm = math.sqrt(sum(v * v for v in rvec))
                if rnorm == 0.0:
                    sims.append(0.0)
                else:
                    dot = sum(a * b for a, b in zip(cvec, rvec))
                    sims.append(dot / (cnorm * rnorm))
            total += sum(sims) / len(sims)
            used += 1

        return total / used if used else 0.0


def build_context_from_rows(rows: Sequence[dict[str, Any]]) -> CIDErContext:
    """Build an IDF context from dataset rows carrying ``answers``/``answer``."""
    groups: list[list[str]] = []
    for row in rows:
        answers = row.get("answers") or [row.get("answer", "")]
        groups.append([str(a) for a in answers if str(a).strip()])
    return CIDErContext(groups)
