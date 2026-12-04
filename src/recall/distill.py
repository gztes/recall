"""Distillation data: a bigger local model answers, a smaller one learns from it.

For each sampled chunk of your notes the teacher writes a question that chunk
answers. The question then goes through the real pipeline (hybrid search, the
same grounded prompt), and the teacher's answer becomes the training target.
So the student learns to read sources the way it will see them in `recall ask`.
"""

from __future__ import annotations

import re

from recall.answer import CITATION
from recall.bm25 import tokenize

DECLINE = re.compile(r"\b(do not|don't|does not|doesn't|cannot|can't|not (provide|mention|state|specif))", re.I)


def clean_question(raw: str) -> str | None:
    """First line of the teacher's reply, tidied; None if it isn't a usable question."""
    line = raw.strip().splitlines()[0] if raw.strip() else ""
    line = re.sub(r"^\s*(\d+[.)]|[-*]|Question:)\s*", "", line).strip().strip('"\'“”').strip()
    if not line.endswith("?") or len(line) < 15:
        return None
    return line


def too_similar(question: str, held_out: list[str], threshold: float = 0.5) -> bool:
    """Word overlap (Jaccard) with any test question: keeps the eval honest."""
    words = set(tokenize(question))
    for other in held_out:
        theirs = set(tokenize(other))
        if words and theirs and len(words & theirs) / len(words | theirs) >= threshold:
            return True
    return False


def keep_answer(text: str) -> bool:
    """Train only on answers that cite a source or honestly say it isn't there."""
    return bool(text.strip()) and bool(CITATION.search(text) or DECLINE.search(text))
