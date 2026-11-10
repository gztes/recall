import json

import pytest

from recall.evaluate import evaluate, load_cases
from recall.index import Hit


def fake_search(results_by_question):
    def search(question, k):
        return [Hit(p, p, "", 1.0) for p in results_by_question[question]][:k]

    return search


CASES = [
    {"question": "q1", "expected": "a.md"},  # found at rank 1
    {"question": "q2", "expected": "b.md"},  # found at rank 2
    {"question": "q3", "expected": "c.md"},  # not found
]
SEARCH = fake_search({"q1": ["a.md", "x.md"], "q2": ["x.md", "b.md"], "q3": ["x.md", "y.md"]})


def test_hit_rate_is_share_of_questions_whose_note_is_in_top_k():
    assert evaluate(CASES, SEARCH, k=2).hit_rate == pytest.approx(2 / 3)


def test_mrr_rewards_finding_the_note_earlier():
    # (1/1 + 1/2 + 0) / 3
    assert evaluate(CASES, SEARCH, k=2).mrr == pytest.approx(0.5)


def test_rank_is_recorded_per_question_and_none_when_missed():
    ranks = [row.rank for row in evaluate(CASES, SEARCH, k=2).rows]
    assert ranks == [1, 2, None]


def test_one_note_appearing_in_several_chunks_counts_at_its_first_rank():
    search = fake_search({"q": ["x.md", "x.md", "a.md"]})
    assert evaluate([{"question": "q", "expected": "a.md"}], search, k=3).rows[0].rank == 2


def test_load_cases_reads_jsonl_and_skips_blank_lines(tmp_path):
    f = tmp_path / "eval.jsonl"
    f.write_text(json.dumps(CASES[0]) + "\n\n" + json.dumps(CASES[1]) + "\n", encoding="utf-8")
    assert load_cases(f) == CASES[:2]
