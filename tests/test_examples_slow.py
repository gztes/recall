"""End-to-end retrieval quality on the bundled example notes, with the real
embedding model. Run with: pytest -m slow"""

from pathlib import Path

import pytest

from recall.evaluate import evaluate, load_cases
from recall.index import NoteIndex
from recall.loader import load_notes

EXAMPLES = Path(__file__).parent.parent / "examples"


@pytest.mark.slow
def test_real_embeddings_find_the_right_note_for_reworded_questions(tmp_path):
    idx = NoteIndex(tmp_path)
    idx.sync(load_notes(EXAMPLES / "notes"))
    result = evaluate(load_cases(EXAMPLES / "eval.jsonl"), idx.search, k=3)
    assert result.hit_rate >= 0.9
    assert result.mrr >= 0.75
