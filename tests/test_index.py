from recall.index import NoteIndex
from recall.loader import Note


def note(path, text):
    return Note(path=path, title=path.removesuffix(".md"), text=text, sha=str(hash(text)))


KELLY = note("kelly.md", "The Kelly criterion sizes a bet as edge divided by odds.")
ATTN = note("attention.md", "Attention lets each token weigh every other token in the sequence.")


def test_first_sync_adds_every_note(tmp_path, embed):
    report = NoteIndex(tmp_path, embed_model=embed).sync([KELLY, ATTN])
    assert (report.added, report.updated, report.removed, report.unchanged) == (2, 0, 0, 0)


def test_second_sync_with_same_notes_changes_nothing(tmp_path, embed):
    idx = NoteIndex(tmp_path, embed_model=embed)
    idx.sync([KELLY, ATTN])
    report = idx.sync([KELLY, ATTN])
    assert (report.added, report.updated, report.removed, report.unchanged) == (0, 0, 0, 2)


def test_edited_note_is_reindexed_and_old_text_is_gone(tmp_path, embed):
    idx = NoteIndex(tmp_path, embed_model=embed)
    idx.sync([KELLY, ATTN])
    edited = note("kelly.md", "Fractional Kelly halves the bet to cut volatility.")
    report = idx.sync([edited, ATTN])
    assert report.updated == 1
    texts = [h.text for h in idx.search("Kelly bet", k=5)]
    assert any("Fractional" in t for t in texts)
    assert not any("edge divided by odds" in t for t in texts)


def test_deleted_note_is_removed_from_results(tmp_path, embed):
    idx = NoteIndex(tmp_path, embed_model=embed)
    idx.sync([KELLY, ATTN])
    report = idx.sync([ATTN])
    assert report.removed == 1
    assert all(h.path != "kelly.md" for h in idx.search("Kelly criterion bet", k=5))


def test_search_ranks_the_relevant_note_first(tmp_path, embed):
    idx = NoteIndex(tmp_path, embed_model=embed)
    idx.sync([KELLY, ATTN])
    top = idx.search("how does attention weigh each token", k=2)[0]
    assert top.path == "attention.md"
    assert top.title == "attention"
    assert 0 <= top.score <= 1


def test_search_respects_k(tmp_path, embed):
    idx = NoteIndex(tmp_path, embed_model=embed)
    idx.sync([KELLY, ATTN])
    assert len(idx.search("anything", k=1)) == 1


def test_index_persists_between_runs(tmp_path, embed):
    NoteIndex(tmp_path, embed_model=embed).sync([KELLY, ATTN])
    reopened = NoteIndex(tmp_path, embed_model=embed)
    assert reopened.search("Kelly criterion", k=1)[0].path == "kelly.md"
    assert reopened.sync([KELLY, ATTN]).unchanged == 2


def test_long_note_is_split_into_several_chunks(tmp_path, embed):
    long_text = " ".join(f"Sentence number {i} about portfolio risk." for i in range(400))
    idx = NoteIndex(tmp_path, embed_model=embed, chunk_size=128, chunk_overlap=16)
    idx.sync([note("long.md", long_text)])
    assert idx.chunk_count() > 1


def test_search_finds_an_exact_term_that_embeddings_rank_last(tmp_path, embed):
    # the test embedding ignores digits, so only keyword search can see "1987"
    notes = [Note(f"n{i}.md", "Report", "quarterly report", f"n{i}") for i in range(7)]
    target = "report 1987 about sourdough bakeries opening near several northern harbours"
    notes.append(Note("target.md", "Report", target, "t"))
    idx = NoteIndex(tmp_path, embed_model=embed)
    idx.sync(notes)
    assert "target.md" in [h.path for h in idx.search("report 1987", k=5)]
