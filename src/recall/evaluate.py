"""Measuring retrieval, the part of RAG you can actually score.

If the right note isn't retrieved, the best model in the world can't answer
from it. So the eval asks: for each question, does the note that holds the
answer show up in the top k results, and how high?

- hit rate @k: share of questions whose note appears in the top k
- MRR (mean reciprocal rank): average of 1/rank, so rank 1 scores 1.0,
  rank 2 scores 0.5, a miss scores 0

Rank counts distinct notes, since one note can come back as several chunks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from recall.index import Hit


@dataclass(frozen=True)
class Row:
    question: str
    expected: str
    rank: int | None
    retrieved: list[str]


@dataclass(frozen=True)
class EvalResult:
    k: int
    hit_rate: float
    mrr: float
    rows: list[Row]


def load_cases(path: Path | str) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def evaluate(cases: list[dict], search: Callable[[str, int], list[Hit]], k: int = 5) -> EvalResult:
    rows = []
    for case in cases:
        notes = list(dict.fromkeys(h.path for h in search(case["question"], k)))
        rank = notes.index(case["expected"]) + 1 if case["expected"] in notes else None
        rows.append(Row(case["question"], case["expected"], rank, notes))
    n = len(rows) or 1
    return EvalResult(
        k=k,
        hit_rate=sum(r.rank is not None for r in rows) / n,
        mrr=sum(1 / r.rank for r in rows if r.rank) / n,
        rows=rows,
    )
