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
