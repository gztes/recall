"""The answer log: every local answer, and your verdict on it, in one JSONL file.

Each answer is stored with the exact prompt the model saw, so a marked answer
can go straight into the next training set: /good keeps the answer as the
target, /bad with a correction replaces it.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from recall.answer import build_messages
from recall.index import Hit


class Log:
    def __init__(self, path: Path | str):
        self.path = Path(path)

    def _append(self, row: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def answer(self, question: str, hits: list[Hit], text: str, model: str) -> str:
        entry = uuid.uuid4().hex[:12]
        system, user = build_messages(question, hits)
        self._append({
            "id": entry, "kind": "answer", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model": model, "question": question, "sources": [h.path for h in hits],
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user},
                         {"role": "assistant", "content": text}],
        })
        return entry

    def quiz(self, hit: Hit, question: str, user_answer: str, feedback: str, model: str) -> str:
        entry = uuid.uuid4().hex[:12]
        self._append({
            "id": entry, "kind": "quiz", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model": model, "source": hit.path, "passage": hit.text, "question": question,
            "user_answer": user_answer, "feedback": feedback,
        })
        return entry

    def mark(self, entry: str, verdict: str, correction: str | None = None) -> None:
        self._append({"mark": entry, "verdict": verdict, "correction": correction})
