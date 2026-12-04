from recall.distill import clean_question, keep_answer, too_similar

HELD_OUT = ["When should a company not use blockchain?"]


def test_clean_question_strips_numbering_and_quotes():
    assert clean_question('1. "What is the circular inflow?"\nextra') == "What is the circular inflow?"


def test_clean_question_rejects_non_questions():
    assert clean_question("Here is a question about leasing.") is None
    assert clean_question("Why?") is None  # too short to be useful


def test_too_similar_catches_rewordings_of_held_out_questions():
    assert too_similar("When should a company not use a blockchain?", HELD_OUT)
    assert not too_similar("How is circular outflow calculated?", HELD_OUT)


def test_keep_answer_needs_a_citation_or_an_honest_decline():
    assert keep_answer("Products sit on the bank's balance sheet [2].")
    assert keep_answer("The sources do not provide that number.")
    assert not keep_answer("Products sit on the bank's balance sheet.")
    assert not keep_answer("")
