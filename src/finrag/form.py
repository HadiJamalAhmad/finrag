"""Is the answer an answer, or a copy of the excerpts?

Found on 2026-12-08 while filming the demo: asked "What were Apple's total net sales in
2026?", llama-3b returned excerpt [1] verbatim, its "[1] (AAPL 10-K ...)" header
included. Every guardrail passed it: the figures check confirms each number is in the
cited text, and a copy satisfies that perfectly. The eval could not see it either: it
only scored "answered or refused".

Two signals, both cheap and model-independent:
- copy_ratio: the share of the answer's 8-word sequences found word for word in the
  excerpts. A sentence that quotes a figure shares a few; a pasted passage shares
  nearly all of them.
- echoed_header: the answer starts like an excerpt, "[n] (TICKER ...".

Short answers (fewer than MIN_WORDS words) are never judged copies: one sentence that
quotes the filing's own wording is what a good answer looks like.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

NGRAM = 8
MIN_WORDS = 25
# Decided before the first measurement: above this share of copied 8-grams, the answer
# is a copy. Not tuned on the runs it judges.
MAX_COPY_RATIO = 0.6

_WORD = re.compile(r"[a-z0-9$%.,]+")
_HEADER = re.compile(r"^\s*\[\d+\]\s*\(")
_CITE = re.compile(r"\[\d+\]")


@dataclass(frozen=True)
class FormCheck:
    copy_ratio: float
    echoed_header: bool
    copied: bool


def _words(text: str) -> list[str]:
    return _WORD.findall(_CITE.sub(" ", text).lower())


def _ngrams(words: list[str]) -> set[tuple[str, ...]]:
    return {tuple(words[i:i + NGRAM]) for i in range(len(words) - NGRAM + 1)}


def check(answer: str, excerpts: list[str]) -> FormCheck:
    words = _words(answer)
    header = bool(_HEADER.match(answer))
    grams = _ngrams(words)
    if not grams:
        return FormCheck(0.0, header, header)
    pool: set[tuple[str, ...]] = set()
    for text in excerpts:
        pool |= _ngrams(_words(text))
    ratio = round(len(grams & pool) / len(grams), 3)
    copied = header or (len(words) >= MIN_WORDS and ratio > MAX_COPY_RATIO)
    return FormCheck(ratio, header, copied)


def contains_figure(answer: str, accepted: list[str]) -> bool:
    """Does the answer state the expected figure? Any accepted spelling, compared without
    thousands separators or spaces ("478,834" matches "478834" and "$478,834 million")."""
    flat = re.sub(r"[,\s]", "", answer.lower())
    return any(re.sub(r"[,\s]", "", a.lower()) in flat for a in accepted)
