"""Keyword search from scratch: tokenizer -> inverted index -> TF-IDF -> BM25.

Uses no search libraries. Written as a learning project: the BM25 scoring and parts
of TF-IDF were written with an AI assistant. index.py combines this with embedding search.
"""

from __future__ import annotations

import math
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


# ---------------------------------------------------------------------------
# Step 3: TF-IDF
#
# idf(term): how much a word tells you. ln(N / df), where N is the number of
# notes and df is how many notes contain the term. A word in no note scores 0.
#
# tfidf_scores(query): for each note sharing a word with the query, add up
# count * idf over the query's words. Notes that share none are left out.
# ---------------------------------------------------------------------------
def idf(term: str, index: dict[str, dict[str, int]], n_docs: int) -> float:
    if term not in index: return 0
    return math.log(n_docs / len(index[term]))


def tfidf_scores(query: str, index: dict[str, dict[str, int]], n_docs: int) -> dict[str, float]:
    scores = {}
    for term in tokenize(query):
        if term not in index: continue
        for note, count in index[term].items():
            if note not in scores: scores[note] = 0
            scores[note] += count * idf(term, index, n_docs)
    return scores


# ---------------------------------------------------------------------------
# Step 4: BM25
#
# TF-IDF with two fixes: repetition levels off (K1), and long notes are
# penalised (B). `lengths` is note -> number of tokens.
#
#   bm25_idf = ln(1 + (N - df + 0.5) / (df + 0.5))
#   score    = bm25_idf * f * (K1 + 1) / (f + K1 * (1 - B + B * length / average))
# ---------------------------------------------------------------------------
K1 = 1.5
B = 0.75


def bm25_idf(term: str, index: dict[str, dict[str, int]], n_docs: int) -> float:
    if term not in index: return 0
    df = len(index[term])
    return math.log(1 + (n_docs - df + 0.5) / (df + 0.5))


def bm25_scores(
    query: str, index: dict[str, dict[str, int]], lengths: dict[str, int]
) -> dict[str, float]:
    if not lengths: return {}
    n_docs = len(lengths)
    average = sum(lengths.values()) / n_docs
    scores = {}
    for term in tokenize(query):
        if term not in index: continue
        for note, count in index[term].items():
            if note not in scores: scores[note] = 0
            bottom = count + K1 * (1 - B + B * lengths[note] / average)
            scores[note] += bm25_idf(term, index, n_docs) * count * (K1 + 1) / bottom
    return scores
