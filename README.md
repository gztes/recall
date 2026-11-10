# recall

Ask questions about your own notes and get answers that cite the exact note they came from.

`recall` is a small retrieval-augmented generation (RAG) pipeline built from scratch: local embeddings, a local vector database, and Claude for the final answer. Point it at a folder of Markdown or text files (an Obsidian vault works as is) and ask away.

```text
$ recall search "how big should my position be" -k 2
[1] 0.63  quant/kelly.md
    # Kelly criterion Kelly tells you what fraction of your bankroll to stake on a bet with a known edge: edge divided by odds. It maximises the long-run [...]
[2] 0.62  ml/attention.md
    # Attention Attention lets every token in a sequence look at every other token and decide how much each one matters for its own representation. Each token [...]
```

The note never says "position", but the Kelly note still comes first. That's semantic search at work. `recall ask` then hands the top chunks to Claude, which answers and cites them as `[1]`, `[2]`.

## How it works

```mermaid
flowchart LR
    A[Notes folder] -->|load, strip frontmatter| B[Notes]
    B -->|split ~512 tokens, 64 overlap| C[Chunks]
    C -->|bge-small embeddings, local| D[(Chroma vector DB)]
    Q[Question] -->|same embedding model| E[Query vector]
    E -->|top-k by cosine similarity| D
    D --> F[Numbered sources]
    F -->|answer only from these, cite n| G[Claude]
    G --> H[Answer + citations]
```

| Step | File | What happens |
|---|---|---|
| Load | `src/recall/loader.py` | Reads `.md`/`.txt`, skips hidden folders like `.obsidian`, strips YAML frontmatter, takes the title from the first heading, hashes the content. |
| Chunk, embed, store | `src/recall/index.py` | Splits each note into overlapping chunks, embeds them with `BAAI/bge-small-en-v1.5` on CPU, stores them in Chroma. A manifest of content hashes means re-indexing only re-embeds notes that changed. |
| Retrieve | `src/recall/index.py` | Embeds the question with the same model and returns the k nearest chunks. |
| Generate | `src/recall/answer.py` | Pastes the chunks into the prompt as numbered sources, tells Claude to answer only from them and cite `[n]`, then maps the citations back to files. |
| Evaluate | `src/recall/evaluate.py` | Scores retrieval with hit rate@k and MRR against a set of questions with known answers. |

## Results

Retrieval on the bundled example notes (10 notes on ML, quant finance and studying), with 15 questions deliberately worded differently from the notes, so keyword matching alone wouldn't find them:

| Metric | Score |
|---|---|
| Hit rate @3 (right note in the top 3) | **100%** (15/15) |
| Hit rate @1 (right note ranked first) | 80% (12/15) |
| MRR | **0.89** |

```bash
recall index examples/notes
recall eval examples/eval.jsonl -k 3
```

The misses show where it struggles. Note also how close the scores above are (0.63 vs 0.62): a small embedding model separates topics only narrowly. "Why do we divide by the square root of the dimension in transformers" put the attention note third. The note says "key dimension" and "softmax saturation", and a small embedding model doesn't fully connect "transformers" to "attention". That's the case for trying a larger embedding model or adding a reranker (see Next steps).

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/gztes/recall && cd recall
uv venv && uv pip install -e ".[dev]"
cp .env.example .env            # add ANTHROPIC_API_KEY, only needed for `ask`

recall index ~/path/to/your/notes   # first run downloads the ~130 MB embedding model
recall search "kelly criterion"     # retrieval only, no API call
recall ask "what did I write about the kelly criterion?"
```

The index lives in `.recall/` (git-ignored). Run `recall index` again after editing notes. Only changed notes are re-embedded.

## Design decisions

- **Local embeddings, cloud generation.** Embedding every note is the high-volume step, so it runs locally and for free (FastEmbed, ONNX on CPU). Only the question and the few retrieved chunks go to Claude. That keeps most of the notes on the machine and the cost per question to cents.
- **Chunking with overlap.** Whole notes would bury the one relevant paragraph in a long file. Chunks of about 512 tokens with 64 tokens of overlap keep a sentence that crosses a boundary from being cut in half. The note title goes into each chunk's embedding text, so the topic stays attached to its chunks.
- **Numbered sources and forced citations.** The model is told to answer only from the sources and to say so when they don't contain the answer. The citation numbers are parsed and mapped back to file paths, and out-of-range numbers are dropped, so every claim can be checked against a real file.
- **Incremental indexing.** A manifest of SHA-256 hashes per note decides what to re-embed. The manifest is saved after each note, so an interrupted run resumes instead of starting over.
- **Retrieval is what gets measured.** Generation quality is hard to score automatically, but if retrieval misses the right note, no model can answer from it. So the eval checks retrieval with standard IR metrics, and `pytest -m slow` fails if quality drops below hit@3 = 0.9.
- **Tests run offline.** The unit tests swap the real model for a deterministic bag-of-words embedding, and the Claude client for a recording fake, so the 32 fast tests run in seconds with no network.

## Tests

```bash
pytest            # 32 fast tests, offline
pytest -m slow    # end-to-end retrieval quality with the real embedding model
```

## Next steps

- Hybrid search: combine BM25 keyword scores with vector scores, to help exact terms like ticker symbols or acronyms.
- A cross-encoder reranker over the top 20 chunks, to fix the rank-3 misses above.
- Compare embedding models (bge-small vs bge-base vs a multilingual model for French notes) with the same eval.
- PDF support.

## Stack

Python · LlamaIndex · ChromaDB · FastEmbed (`bge-small-en-v1.5`) · Claude (Anthropic SDK) · pytest

MIT licensed.
