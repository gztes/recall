from types import SimpleNamespace

from recall.answer import NO_ANSWER, answer, build_messages
from recall.index import Hit

HITS = [
    Hit("finance/kelly.md", "Kelly", "Kelly sizes a bet as edge over odds.", 0.8),
    Hit("ml/attention.md", "Attention", "Attention weighs tokens.", 0.4),
]


class FakeClaude:
    """Records the request and returns a canned reply, like the Anthropic client."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = []
        self.beta = SimpleNamespace(messages=self)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text=self.reply),
            ],
        )


def test_refusal_is_reported_instead_of_empty_text():
    claude = FakeClaude("")
    claude.create = lambda **kw: SimpleNamespace(stop_reason="refusal", content=[])
    result = answer("q", HITS, client=claude, model="m")
    assert "declined" in result.text.lower()
    assert result.cited == []


def test_prompt_numbers_each_source_with_its_path():
    _, user = build_messages("How big should a bet be?", HITS)
    assert "[1] Kelly (finance/kelly.md)" in user
    assert "[2] Attention (ml/attention.md)" in user
    assert "How big should a bet be?" in user


def test_system_prompt_forbids_answering_beyond_the_sources():
    system, _ = build_messages("q", HITS)
    assert "only" in system.lower() and "notes" in system.lower()


def test_answer_returns_only_the_sources_claude_cited():
    claude = FakeClaude("Bet edge over odds [1].")
    result = answer("How big should a bet be?", HITS, client=claude, model="m")
    assert result.text == "Bet edge over odds [1]."
    assert [s.path for s in result.cited] == ["finance/kelly.md"]


def test_answer_sends_question_to_the_chosen_model():
    claude = FakeClaude("x [1]")
    answer("q", HITS, client=claude, model="claude-test")
    assert claude.calls[0]["model"] == "claude-test"


def test_citation_numbers_out_of_range_are_ignored():
    claude = FakeClaude("See [2] and [7].")
    result = answer("q", HITS, client=claude, model="m")
    assert [s.path for s in result.cited] == ["ml/attention.md"]


def test_no_hits_means_no_api_call_and_an_honest_reply():
    claude = FakeClaude("should not be used")
    result = answer("q", [], client=claude, model="m")
    assert result.text == NO_ANSWER
    assert result.cited == []
    assert claude.calls == []
