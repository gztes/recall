"""`ask --local`: the same grounded prompt, answered by Ollama on this machine."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from recall.answer import NO_ANSWER
from recall.cli import main
from recall.index import Hit
from recall.local import LocalModelError, answer_local

FIXTURES = Path(__file__).parent / "fixtures" / "notes"
HITS = [
    Hit("finance/kelly.md", "Kelly", "Kelly sizes a bet as edge over odds.", 0.8),
    Hit("ml/attention.md", "Attention", "Attention weighs tokens.", 0.4),
]


@pytest.fixture(autouse=True)
def _default_local_model(monkeypatch):
    """Ignore the developer's own RECALL_LOCAL_MODEL, so tests see the built-in default."""
    monkeypatch.delenv("RECALL_LOCAL_MODEL", raising=False)


@pytest.fixture
def ollama():
    """A real HTTP server that speaks Ollama's /api/chat, so the wire format is tested."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            self.server.requests.append((self.path, json.loads(body)))
            payload = json.dumps(self.server.reply).encode()
            self.send_response(self.server.status)
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.requests, server.status = [], 200
    server.reply = {"message": {"content": "Bet edge over odds [1]."}}
    server.url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_local_answer_returns_text_with_only_the_cited_sources(ollama):
    result = answer_local("How big should a bet be?", HITS, model="qwen3:4b", url=ollama.url)
    assert result.text == "Bet edge over odds [1]."
    assert [h.path for h in result.cited] == ["finance/kelly.md"]


def test_local_request_carries_the_grounded_prompt_and_model(ollama):
    answer_local("How big should a bet be?", HITS, model="qwen3:4b", url=ollama.url)
    path, body = ollama.requests[0]
    system, user = body["messages"]
    assert path == "/api/chat"
    assert body["model"] == "qwen3:4b"
    assert "only" in system["content"]
    assert "[1] Kelly (finance/kelly.md)" in user["content"]


def test_local_request_fits_six_chunks_in_the_context_window(ollama):
    # Ollama silently drops the start of a prompt longer than num_ctx
    answer_local("q", HITS, model="qwen3:4b", url=ollama.url)
    assert ollama.requests[0][1]["options"]["num_ctx"] >= 8192


def test_thinking_is_left_out_of_the_answer(ollama):
    ollama.reply = {"message": {"content": "<think>maybe [2]?</think>\nEdge over odds [1]."}}
    result = answer_local("q", HITS, model="qwen3:4b", url=ollama.url)
    assert result.text == "Edge over odds [1]."
    assert [h.path for h in result.cited] == ["finance/kelly.md"]


def test_no_hits_means_no_local_call(ollama):
    assert answer_local("q", [], model="qwen3:4b", url=ollama.url).text == NO_ANSWER
    assert ollama.requests == []


def test_missing_model_says_how_to_get_it(ollama):
    ollama.status, ollama.reply = 404, {"error": "model 'nope' not found"}
    with pytest.raises(LocalModelError, match="ollama pull nope"):
        answer_local("q", HITS, model="nope", url=ollama.url)


def test_ollama_not_running_is_a_clear_error():
    with pytest.raises(LocalModelError, match="Ollama"):
        answer_local("q", HITS, model="qwen3:4b", url="http://127.0.0.1:9")


def test_notes_are_never_sent_to_another_machine():
    with pytest.raises(LocalModelError, match="this machine"):
        answer_local("q", HITS, model="qwen3:4b", url="http://example.com:11434")


def test_cloud_hosted_ollama_models_are_refused(ollama):
    # Ollama forwards "-cloud" models to its own servers, so they aren't local
    for name in ["qwen3.5:cloud", "qwen3-coder:480b-cloud"]:
        with pytest.raises(LocalModelError, match="this machine"):
            answer_local("q", HITS, model=name, url=ollama.url)
    assert ollama.requests == []


def test_ask_local_works_without_a_claude_key(tmp_path, embed, capsys, monkeypatch, ollama):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("RECALL_MODEL", "claude-test")  # must not leak into --local
    monkeypatch.setenv("RECALL_OLLAMA_URL", ollama.url)
    main(["index", str(FIXTURES), "--home", str(tmp_path)], embed_model=embed)
    code = main(["ask", "Kelly odds", "--local", "--home", str(tmp_path)], embed_model=embed)
    out = capsys.readouterr().out
    assert code == 0
    assert "Bet edge over odds" in out and "Sources:" in out
    assert ollama.requests[0][1]["model"] == "qwen3:1.7b"


def test_ask_local_reports_failure_and_exits_1(tmp_path, embed, capsys, monkeypatch):
    monkeypatch.setenv("RECALL_OLLAMA_URL", "http://127.0.0.1:9")
    main(["index", str(FIXTURES), "--home", str(tmp_path)], embed_model=embed)
    code = main(["ask", "Kelly odds", "--local", "--home", str(tmp_path)], embed_model=embed)
    assert code == 1
    assert "Ollama" in capsys.readouterr().out


def test_thinking_without_an_opening_tag_is_left_out(ollama):
    # what qwen3:4b really sends when asked not to think
    ollama.reply = {"message": {"content": "Let me look at [2].\n</think>\n\nEdge over odds [1]."}}
    result = answer_local("q", HITS, model="qwen3:4b", url=ollama.url)
    assert result.text == "Edge over odds [1]."
    assert [h.path for h in result.cited] == ["finance/kelly.md"]


def ask(tmp_path, embed, capsys, notes, *flags):
    home = str(tmp_path / "home")
    main(["index", str(notes), "--home", home], embed_model=embed)
    capsys.readouterr()
    main(["ask", "Kelly odds", "--home", home, *flags], embed_model=embed)
    return capsys.readouterr().out


def test_ask_local_quotes_each_cited_passage_in_full(tmp_path, embed, capsys, monkeypatch, ollama):
    monkeypatch.setenv("RECALL_OLLAMA_URL", ollama.url)
    notes = tmp_path / "notes"
    notes.mkdir()
    filler = "Kelly odds filler words. " * 20
    (notes / "kelly.md").write_text(f"{filler}\n\n| Edge | Odds |\n|---|---|\n| 9.1% | 2 |\n", encoding="utf-8")
    sources = ask(tmp_path, embed, capsys, notes, "--local").split("Sources:")[1]
    assert "[1] kelly.md" in sources
    assert "      | Edge | Odds |\n" in sources  # line breaks kept, so tables stay readable
    assert "      | 9.1% | 2 |" in sources  # not cut short


def test_ask_local_does_not_quote_uncited_passages(tmp_path, embed, capsys, monkeypatch, ollama):
    monkeypatch.setenv("RECALL_OLLAMA_URL", ollama.url)
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "kelly.md").write_text("Kelly odds.", encoding="utf-8")
    (notes / "bread.md").write_text("Sourdough rises overnight.", encoding="utf-8")
    out = ask(tmp_path, embed, capsys, notes, "--local")
    assert ("Kelly odds." in out) + ("Sourdough rises" in out) == 1


def test_plain_prompt_call_keeps_the_model_loaded_between_questions(ollama):
    from recall.local import complete_local

    ollama.reply = {"message": {"content": "<think>hm</think>What is Kelly?"}}
    assert complete_local("write a question", model="m", url=ollama.url) == "What is Kelly?"
    body = ollama.requests[-1][1]
    assert body["messages"] == [{"role": "user", "content": "write a question"}]
    assert body["keep_alive"] == "30m"


def test_ask_local_logs_the_answer_for_later_training(tmp_path, embed, capsys, monkeypatch, ollama):
    monkeypatch.setenv("RECALL_OLLAMA_URL", ollama.url)
    main(["index", str(FIXTURES), "--home", str(tmp_path)], embed_model=embed)
    main(["ask", "Kelly odds", "--local", "--home", str(tmp_path)], embed_model=embed)
    row = json.loads((tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["question"] == "Kelly odds" and row["model"] == "qwen3:1.7b"


def test_chat_answers_typed_questions_with_the_configured_model(tmp_path, embed, capsys, monkeypatch, ollama):
    monkeypatch.setenv("RECALL_OLLAMA_URL", ollama.url)
    monkeypatch.setenv("RECALL_LOCAL_MODEL", "recall-qwen")
    lines = iter(["Kelly odds", "/good", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    main(["index", str(FIXTURES), "--home", str(tmp_path)], embed_model=embed)
    code = main(["chat", "--home", str(tmp_path)], embed_model=embed)
    out = capsys.readouterr().out
    assert code == 0 and "Bet edge over odds" in out
    assert ollama.requests[-1][1]["model"] == "recall-qwen"
    rows = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["verdict"] == "good"
