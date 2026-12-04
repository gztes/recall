"""Quiz yourself on your notes: read a passage first, then answer a question on it.

The passage comes first on purpose: you can't recall what you never learned, so
the quiz teaches, then tests. The local model writes the question and checks
your answer against the passage, and the passage is shown again so you can
check the check.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from pathlib import Path

from recall.distill import clean_question
from recall.index import Hit

ASK_FOR_QUESTION = (
    "Below is a passage from a student's notes. Write ONE specific question that this "
    "passage answers, the kind a student revising for an exam would ask: a number, a "
    "definition, a condition, a comparison or a calculation. Reply with only the question.\n\n"
)
GRADE = (
    "You check a student's answer against their own notes. Use only the passage.\n"
    "First line: CORRECT, PARTLY or WRONG. Then one or two short sentences: what was right, "
    "and what was missing or wrong, quoting the passage.\n\n"
    "Passage:\n{passage}\n\nQuestion: {question}\n\nStudent's answer: {answer}"
)


def load_exclude(home: Path | str) -> tuple[str, ...]:
    """Path fragments to keep out of quizzes and training, from <home>/exclude.txt if present."""
    path = Path(home) / "exclude.txt"
    if not path.exists():
        return ()
    lines = path.read_text(encoding="utf-8").splitlines()
    return tuple(line.strip().lower() for line in lines if line.strip() and not line.startswith("#"))


def pick_passage(
    search: Callable[[str, int], list[Hit]],
    chunks: list[tuple[str, str, str]],
    topic: str | None,
    rng: random.Random,
    exclude: tuple[str, ...] = (),
) -> Hit | None:
    """One of the top 3 chunks for a topic, or a random substantial chunk from all notes."""
    if topic:
        pool = search(topic, 3)
    else:
        pool = [Hit(p, t, text, 0.0) for p, t, text in chunks if len(text) > 300]
    pool = [h for h in pool if not any(x in h.path.replace("\\", "/").lower() for x in exclude)]
    return rng.choice(pool) if pool else None


class Quiz:
    def __init__(self, model: Callable[[str], str], pick: Callable[[str | None], Hit | None] | None = None):
        self.model = model  # prompt in, reply out
        self.pick = pick

    def question(self, hit: Hit) -> str | None:
        return clean_question(self.model(ASK_FOR_QUESTION + hit.text))

    def grade(self, hit: Hit, question: str, answer: str) -> str:
        return self.model(GRADE.format(passage=hit.text, question=question, answer=answer)).strip()
