"""Step 1 of RAG: read the notes off disk.

Each note becomes a `Note` with a stable id (its path relative to the notes
folder), a title, the cleaned text, and a content hash. The hash is what lets
the indexer re-embed only the notes that changed.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

NOTE_SUFFIXES = {".md", ".markdown", ".txt"}
FRONTMATTER = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.DOTALL)
HEADING = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Note:
    path: str  # relative, forward slashes: the note's id everywhere downstream
    title: str
    text: str
    sha: str


def load_notes(root: Path | str) -> list[Note]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Notes folder not found: {root}")

    notes = []
    for file in sorted(root.rglob("*")):
        rel = file.relative_to(root)
        if not file.is_file() or file.suffix.lower() not in NOTE_SUFFIXES:
            continue
        if any(part.startswith(".") for part in rel.parts):
            continue  # .obsidian, .git, .recall, .trash ...
        raw = file.read_text(encoding="utf-8", errors="replace")
        text = FRONTMATTER.sub("", raw, count=1).strip()
        if not text:
            continue
        heading = HEADING.search(text)
        notes.append(
            Note(
                path=rel.as_posix(),
                title=heading.group(1) if heading else file.stem,
                text=text,
                sha=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
            )
        )
    return notes
