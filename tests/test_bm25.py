from recall.bm25 import tokenize

# ---- Step 1: tokenizer ------------------------------------------------------


def test_lowercases_words():
    assert tokenize("Kelly Criterion") == ["kelly", "criterion"]


def test_splits_on_punctuation():
    assert tokenize("edge/odds, ratio.") == ["edge", "odds", "ratio"]


def test_splits_hyphenated_words():
    assert tokenize("bias-variance tradeoff") == ["bias", "variance", "tradeoff"]


def test_removes_stopwords():
    assert tokenize("What is the size of a bet") == ["size", "bet"]


def test_keeps_numbers_as_tokens():
    assert tokenize("GARCH(1,1) model") == ["garch", "1", "1", "model"]


def test_keeps_accented_letters_in_one_word():
    assert tokenize("Évaluation des modèles") == ["évaluation", "des", "modèles"]


def test_underscores_split_words():
    # \w counts "_" as a word character, which would glue these together
    assert tokenize("snake_case_name") == ["snake", "case", "name"]


def test_empty_text_gives_no_tokens():
    assert tokenize("   \n ") == []


# ---- Step 2: inverted index -------------------------------------------------
from recall.bm25 import build_index  # noqa: E402


def test_index_maps_a_term_to_the_note_containing_it():
    index = build_index({"a.md": "kelly bet", "b.md": "attention"})
    assert index["kelly"] == {"a.md": 1}


def test_index_counts_repeated_terms():
    assert build_index({"a.md": "kelly kelly bet"})["kelly"] == {"a.md": 2}


def test_index_lists_every_note_sharing_a_term():
    index = build_index({"a.md": "risk", "b.md": "risk and return"})
    assert index["risk"] == {"a.md": 1, "b.md": 1}


def test_index_uses_the_tokenizer():
    index = build_index({"a.md": "The Kelly-criterion"})
    assert set(index) == {"kelly", "criterion"}  # lowercased, split, no "the"


def test_empty_collection_gives_empty_index():
    assert build_index({}) == {}


# ---- Step 3: TF-IDF ---------------------------------------------------------
import pytest  # noqa: E402

from recall.bm25 import idf, tfidf_scores  # noqa: E402

DOCS = {
    "a.md": "kelly kelly bet",
    "b.md": "bet risk",
    "c.md": "bet size bet risk",
    "d.md": "attention model token",
}
INDEX = build_index(DOCS)


def test_idf_of_a_rare_word_is_high():
    assert idf("kelly", INDEX, 4) == pytest.approx(1.386, abs=0.001)


def test_idf_of_a_common_word_is_low():
    assert idf("bet", INDEX, 4) == pytest.approx(0.288, abs=0.001)


def test_idf_of_an_unknown_word_is_zero():
    assert idf("zebra", INDEX, 4) == 0


def test_tfidf_matches_the_worked_example():
    scores = tfidf_scores("kelly bet", INDEX, 4)
    assert scores == pytest.approx({"a.md": 3.060, "b.md": 0.288, "c.md": 0.575}, abs=0.001)


def test_tfidf_tokenizes_the_query():
    assert tfidf_scores("What is the KELLY?", INDEX, 4).keys() == {"a.md"}


def test_tfidf_of_an_unknown_word_is_empty():
    assert tfidf_scores("zebra", INDEX, 4) == {}


# ---- Step 4: BM25 -----------------------------------------------------------
from recall.bm25 import bm25_idf, bm25_scores  # noqa: E402

LENGTHS = {"a.md": 3, "b.md": 2, "c.md": 4, "d.md": 3}


def test_bm25_idf_matches_the_worked_example():
    assert bm25_idf("kelly", INDEX, 4) == pytest.approx(1.204, abs=0.001)
    assert bm25_idf("bet", INDEX, 4) == pytest.approx(0.357, abs=0.001)


def test_bm25_idf_of_an_unknown_word_is_zero():
    assert bm25_idf("zebra", INDEX, 4) == 0


def test_bm25_idf_stays_positive_for_a_word_in_every_note():
    index = build_index({"a.md": "bet", "b.md": "bet"})
    assert bm25_idf("bet", index, 2) > 0


def test_bm25_matches_the_worked_example():
    scores = bm25_scores("kelly bet", INDEX, LENGTHS)
    assert scores == pytest.approx({"a.md": 2.077, "b.md": 0.420, "c.md": 0.460}, abs=0.001)


def test_bm25_ranks_the_shorter_note_first_on_equal_counts():
    scores = bm25_scores("risk", INDEX, LENGTHS)
    assert scores == pytest.approx({"b.md": 0.815, "c.md": 0.603}, abs=0.001)


def test_bm25_of_an_unknown_word_is_empty():
    assert bm25_scores("zebra", INDEX, LENGTHS) == {}


def test_bm25_of_an_empty_collection_is_empty():
    assert bm25_scores("kelly", {}, {}) == {}
