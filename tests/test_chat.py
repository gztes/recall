"""`recall chat`, `recall quiz` and the answer log."""

import json
import random

from recall.answer import Answer
from recall.chat import run_chat
from recall.feedback import Log
from recall.index import Hit
from recall.quiz import Quiz, load_exclude, pick_passage

HITS = [
    Hit("finance/kelly.md", "Kelly", "Kelly sizes a bet as edge over odds.", 0.8),
    Hit("ml/attention.md", "Attention", "Attention weighs tokens.", 0.4),
]


def scripted(lines):
    it = iter(lines)

    def fake_input(prompt=""):
        try:
            return next(it)
        except StopIteration:
            raise EOFError

    return fake_input


def chat(tmp_path, lines, answer_text="Bet edge over odds [1].", quiz=None):
    printed = []
    log = Log(tmp_path / "log.jsonl")
    run_chat(
        search=lambda q, k: HITS,
        answer=lambda q, hits: Answer(answer_text, [hits[0]] if "[1]" in answer_text else []),
        log=log,
        model="test-model",
        quiz=quiz,
        input_fn=scripted(lines),
        print_fn=lambda *a: printed.append(" ".join(str(x) for x in a)),
    )
    return "\n".join(printed), log


# --- the log -------------------------------------------------------------------------------

def test_every_answer_is_logged_with_the_prompt_needed_to_train_on_it(tmp_path):
    log = Log(tmp_path / "log.jsonl")
    entry = log.answer("q?", HITS, "a [1].", model="m")
    row = json.loads((tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["id"] == entry and row["question"] == "q?" and row["model"] == "m"
    assert row["messages"][1]["content"].endswith("Question: q?")
    assert row["messages"][2] == {"role": "assistant", "content": "a [1]."}


def test_marks_are_appended_and_keep_a_correction(tmp_path):
    log = Log(tmp_path / "log.jsonl")
    entry = log.answer("q?", HITS, "wrong [1].", model="m")
    log.mark(entry, "bad", "the right answer")
    rows = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[1] == {"mark": entry, "verdict": "bad", "correction": "the right answer"}


# --- chat ----------------------------------------------------------------------------------

def test_a_question_gets_an_answer_and_short_source_links(tmp_path):
    out, _ = chat(tmp_path, ["How big should a bet be?"])
    assert "Bet edge over odds [1]." in out
    assert "[1] finance/kelly.md" in out
    assert "Kelly sizes a bet" not in out  # passages only on /show


def test_show_prints_a_cited_passage_in_full(tmp_path):
    out, _ = chat(tmp_path, ["How big should a bet be?", "/show 1"])
    assert "Kelly sizes a bet as edge over odds." in out


def test_good_and_bad_mark_the_last_answer(tmp_path):
    _, log = chat(tmp_path, ["How big?", "/bad it is edge over odds"])
    rows = [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["verdict"] == "bad" and rows[-1]["correction"] == "it is edge over odds"
    assert rows[-1]["mark"] == rows[0]["id"]


def test_marking_before_any_answer_says_so(tmp_path):
    out, _ = chat(tmp_path, ["/good"])
    assert "Nothing to mark yet" in out


def test_quit_and_end_of_input_both_leave_cleanly(tmp_path):
    out, _ = chat(tmp_path, ["/quit", "never asked"])
    assert "Bet edge" not in out


def test_unknown_command_shows_help(tmp_path):
    out, _ = chat(tmp_path, ["/nope"])
    assert "/quiz" in out and "/bad" in out


# --- quiz ----------------------------------------------------------------------------------

class FakeModel:
    """Returns canned replies in order and records the prompts it was given."""

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def test_quiz_picks_from_search_results_when_given_a_topic():
    hit = pick_passage(lambda q, k: HITS, chunks=[], topic="kelly", rng=random.Random(0))
    assert hit in HITS


def test_quiz_skips_excluded_notes_when_picking_at_random():
    chunks = [("admin/visa.md", "Visa", "x" * 400), ("finance/kelly.md", "Kelly", "y" * 400)]
    for seed in range(10):
        hit = pick_passage(lambda q, k: [], chunks, topic=None, rng=random.Random(seed), exclude=("admin/",))
        assert hit.path == "finance/kelly.md"


def test_exclude_file_is_optional_and_ignores_comments(tmp_path):
    assert load_exclude(tmp_path) == ()
    (tmp_path / "exclude.txt").write_text("# private\nAdmin/\n\n", encoding="utf-8")
    assert load_exclude(tmp_path) == ("admin/",)


def test_quiz_asks_about_the_passage_and_grades_against_it():
    model = FakeModel("1. What does Kelly divide edge by?", "CORRECT\nYes, edge over odds.")
    quiz = Quiz(model)
    question = quiz.question(HITS[0])
    assert question == "What does Kelly divide edge by?"
    feedback = quiz.grade(HITS[0], question, "the odds")
    assert feedback.startswith("CORRECT")
    assert "Kelly sizes a bet as edge over odds." in model.prompts[1]
    assert "the odds" in model.prompts[1]


def test_quiz_in_chat_shows_the_passage_first_then_asks_and_logs(tmp_path):
    quiz_model = FakeModel("What does Kelly divide edge by?", "CORRECT\nedge over odds")
    quiz = Quiz(quiz_model, pick=lambda topic: HITS[0])
    out, log = chat(tmp_path, ["/quiz kelly", "", "the odds"], quiz=quiz)
    assert out.index("Kelly sizes a bet") < out.index("What does Kelly divide edge by?")
    assert "CORRECT" in out
    rows = [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["kind"] == "quiz" and rows[-1]["user_answer"] == "the odds"


def test_a_failed_answer_is_reported_and_the_chat_goes_on(tmp_path):
    calls = []

    def flaky(q, hits):
        calls.append(q)
        if len(calls) == 1:
            raise RuntimeError("Ollama returned an error (500).")
        return Answer("Bet edge over odds [1].", [hits[0]])

    printed = []
    run_chat(search=lambda q, k: HITS, answer=flaky, log=Log(tmp_path / "log.jsonl"), model="m",
             input_fn=scripted(["first", "second"]), print_fn=lambda *a: printed.append(" ".join(map(str, a))))
    out = "\n".join(printed)
    assert "Ollama returned an error (500)." in out and "try again" in out
    assert "Bet edge over odds [1]." in out


def test_ctrl_c_while_waiting_cancels_that_answer_and_the_chat_goes_on(tmp_path):
    calls = []

    def slow(q, hits):
        calls.append(q)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return Answer("Bet edge over odds [1].", [hits[0]])

    printed = []
    run_chat(search=lambda q, k: HITS, answer=slow, log=Log(tmp_path / "log.jsonl"), model="m",
             input_fn=scripted(["first", "second"]), print_fn=lambda *a: printed.append(" ".join(map(str, a))))
    out = "\n".join(printed)
    assert "Cancelled" in out
    assert "Bet edge over odds [1]." in out


def test_says_it_is_thinking_before_a_slow_answer(tmp_path):
    out, _ = chat(tmp_path, ["kelly?"])
    assert out.index("thinking") < out.index("Bet edge over odds")
