"""Keyword search from scratch: tokenizer -> inverted index -> TF-IDF -> BM25.

Written by hand (no search libraries) to learn how keyword search works, then
combined with the embedding search in index.py for hybrid retrieval.
"""

from __future__ import annotations

import re

# Words so common they say nothing about what a note is about.
# They'd match almost every note, so we drop them before indexing.
STOPWORDS = frozenset(
    "a an and are as at be but by do does for from how i if in is it its my of on or "
    "should so than that the their there these this to was what when which who why "
    "will with you your".split()
)


# ---------------------------------------------------------------------------
# Step 1: tokenizer
#
# Turn raw text into the list of terms we will index and search on.
# Rules (each one has a test in tests/test_bm25.py):
#   - lowercase everything, so "Kelly" and "kelly" are the same term
#   - split on anything that isn't a letter or a digit (spaces, punctuation,
#     hyphens, slashes, brackets...)
#   - keep numbers as their own tokens: "GARCH(1,1)" -> garch, 1, 1
#   - keep accented letters (your French notes): "évaluation" stays one word
#   - drop STOPWORDS
#
# Hint: one regular expression does most of the work. Look up `re.findall`
# and what the `\w` character class matches (and what it also matches that
# you might not want).
# ---------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    words = re.findall(r"[^\W_]+", text.lower())  # letters and digits, not "_"
    return [w for w in words if w not in STOPWORDS]


# ---------------------------------------------------------------------------
# Step 2: inverted index
#
# Like the index at the back of a book: for every term, which notes contain it,
# and how many times. Storing the count now saves work in step 3 (TF-IDF needs it).
#
#   docs  = {"a.md": "Kelly bet. Kelly again.", "b.md": "attention"}
#   index = {"kelly": {"a.md": 2}, "bet": {"a.md": 1}, "again": {"a.md": 1},
#            "attention": {"b.md": 1}}
#
# Search then never scans every note: look up the query's terms, and you
# instantly have the only notes that can possibly match.
# ---------------------------------------------------------------------------
def build_index(docs: dict[str, str]) -> dict[str, dict[str, int]]:
    index: dict[str, dict[str, int]] = {}
    for note, text in docs.items():  # go through each note
        for term in tokenize(text):  # tokenize it (step 1)
            if term not in index:  # first time we see this word anywhere
                index[term] = {}
            if note not in index[term]:  # first time we see it in this note
                index[term][note] = 0
            index[term][note] += 1  # count it, per note
    return index
