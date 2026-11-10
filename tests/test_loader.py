from pathlib import Path

from recall.loader import load_notes

FIXTURES = Path(__file__).parent / "fixtures" / "notes"


def by_path(notes):
    return {n.path: n for n in notes}


def test_loads_markdown_and_text_files_with_relative_posix_paths():
    paths = set(by_path(load_notes(FIXTURES)))
    assert paths == {"attention.md", "sub/kelly.md", "descent.txt"}


def test_skips_hidden_folders_like_obsidian_config():
    assert not any(".obsidian" in p for p in by_path(load_notes(FIXTURES)))


def test_strips_yaml_frontmatter_from_text():
    note = by_path(load_notes(FIXTURES))["attention.md"]
    assert "tags:" not in note.text
    assert note.text.startswith("# Attention")


def test_title_comes_from_first_heading():
    assert by_path(load_notes(FIXTURES))["attention.md"].title == "Attention"


def test_title_falls_back_to_filename_without_heading():
    assert by_path(load_notes(FIXTURES))["sub/kelly.md"].title == "kelly"


def test_sha_changes_when_content_changes(tmp_path):
    note_file = tmp_path / "a.md"
    note_file.write_text("first version", encoding="utf-8")
    before = load_notes(tmp_path)[0].sha
    note_file.write_text("second version", encoding="utf-8")
    assert load_notes(tmp_path)[0].sha != before


def test_missing_folder_raises_clear_error(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError, match="Notes folder not found"):
        load_notes(tmp_path / "nope")
