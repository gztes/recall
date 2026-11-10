import json
from pathlib import Path

from recall.cli import main

FIXTURES = Path(__file__).parent / "fixtures" / "notes"


def run(argv, embed, capsys):
    code = main(argv, embed_model=embed)
    return code, capsys.readouterr().out


def test_index_reports_what_it_did(tmp_path, embed, capsys):
    code, out = run(["index", str(FIXTURES), "--home", str(tmp_path)], embed, capsys)
    assert code == 0
    assert "3 added" in out


def test_search_prints_the_matching_note_path(tmp_path, embed, capsys):
    run(["index", str(FIXTURES), "--home", str(tmp_path)], embed, capsys)
    code, out = run(["search", "Kelly criterion bet odds", "--home", str(tmp_path), "-k", "1"], embed, capsys)
    assert code == 0
    assert "sub/kelly.md" in out


def test_search_before_indexing_tells_you_what_to_do(tmp_path, embed, capsys):
    code, out = run(["search", "anything", "--home", str(tmp_path)], embed, capsys)
    assert code == 1
    assert "recall index" in out


def test_eval_prints_hit_rate_and_mrr(tmp_path, embed, capsys):
    run(["index", str(FIXTURES), "--home", str(tmp_path)], embed, capsys)
    cases = tmp_path / "eval.jsonl"
    cases.write_text(json.dumps({"question": "Kelly criterion odds", "expected": "sub/kelly.md"}) + "\n")
    code, out = run(["eval", str(cases), "--home", str(tmp_path), "-k", "2"], embed, capsys)
    assert code == 0
    assert "hit rate@2: 100%" in out
    assert "MRR: 1.00" in out


def test_index_of_missing_folder_fails_cleanly(tmp_path, embed, capsys):
    code, out = run(["index", str(tmp_path / "nope"), "--home", str(tmp_path)], embed, capsys)
    assert code == 1
    assert "Notes folder not found" in out
