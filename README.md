# recall

Ask questions about your own notes and get answers that cite the exact note they came from.

`recall` is a small retrieval-augmented generation (RAG) pipeline built from scratch: local embeddings, a local vector database, and Claude for the final answer. Point it at a folder of Markdown or text files (an Obsidian vault works as is) and ask away.

```text
$ recall search "how big should my position be" -k 2
[1] 0.52  ml/bias-variance.md
    # Bias-variance tradeoff A model's expected error splits into bias (wrong assumptions, underfitting), variance (sensitivity to the particular training [...]
[2] 0.54  quant/kelly.md
    # Kelly criterion Kelly tells you what fraction of your bankroll to stake on a bet with a known edge: edge divided by odds. It maximises the long-run [...]
```

The note never says "position", but semantic search still finds the Kelly note (highest similarity, 0.54). Keyword search has no useful word to match here and pushes another note above it, which is the cost of combining the two (see Results). `recall ask` hands the top chunks to Claude, or to a local model with `--local`, which answers and cites them as `[1]`, `[2]`.

## How it works

```mermaid
flowchart LR
    A[Notes folder] -->|load, strip frontmatter| B[Notes]
    B -->|split ~512 tokens, 64 overlap| C[Chunks]
    C -->|bge-small embeddings, local| D[(Chroma vector DB)]
    Q[Question] -->|same embedding model| E[Query vector]
    E -->|cosine similarity| D
    Q -->|same words| K[BM25 keyword ranking]
    D --> M[Merge rankings]
    K --> M
    M -->|top-k| F[Numbered sources]
    F -->|answer only from these, cite n| G[Claude or local Ollama model]
    G --> H[Answer + citations]
```

| Step | File | What happens |
|---|---|---|
| Load | `src/recall/loader.py` | Reads `.md`/`.txt`, skips hidden folders like `.obsidian`, strips YAML frontmatter, takes the title from the first heading, hashes the content. |
| Chunk, embed, store | `src/recall/index.py` | Splits each note into overlapping chunks, embeds them with `BAAI/bge-small-en-v1.5` on CPU, stores them in Chroma. A manifest of content hashes means re-indexing only re-embeds notes that changed. |
| Retrieve | `src/recall/index.py` | Ranks chunks by embedding similarity and by BM25, and merges the two rankings (reciprocal rank fusion). |
| Keyword scoring | `src/recall/bm25.py` | Tokenizer, inverted index, TF-IDF and BM25 with no search library. |
| Generate | `src/recall/answer.py` | Pastes the chunks into the prompt as numbered sources, tells Claude to answer only from them and cite `[n]`, then maps the citations back to files. `src/recall/local.py` does the same with Ollama. |
| Distil | `src/recall/distill.py`, `training/` | Builds training data from the notes and fine-tunes a small local model (see below). |
| Evaluate | `src/recall/evaluate.py` | Scores retrieval with hit rate@k and MRR against a set of questions with known answers. |

## Results

Retrieval on the bundled example notes (10 notes on ML, quant finance and studying), with 15 questions deliberately worded differently from the notes:

| Metric | Embeddings only | Hybrid |
|---|---|---|
| Hit rate @3 (right note in the top 3) | 100% (15/15) | **100%** (15/15) |
| Hit rate @1 (right note ranked first) | 80% (12/15) | **87%** (13/15) |
| MRR | 0.89 | **0.93** |

```bash
recall index examples/notes
recall eval examples/eval.jsonl -k 3
```

Fifteen questions over ten notes is a small test. Hybrid search is better on average but not on every question: the example at the top is one where it ranks the right note lower than embeddings alone.

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/gztes/recall && cd recall
uv venv && uv pip install -e ".[dev]"
cp .env.example .env            # add ANTHROPIC_API_KEY, only needed for `ask` without --local

recall index ~/path/to/your/notes   # first run downloads the ~130 MB embedding model
recall search "kelly criterion"     # retrieval only, no API call
recall ask "what did I write about the kelly criterion?"
recall ask "what did I write about the kelly criterion?" --local   # Ollama, no API key
recall chat                         # type questions in a loop, local model
recall quiz "kelly criterion"       # read a passage, then answer a question on it
```

`--local` needs [Ollama](https://ollama.com) and a model (`ollama pull qwen3:1.7b`, or pick one with `--model`). It only talks to this machine, and prints each cited passage in full. Check those: the base 1.7B model misreads its sources and gives confidently wrong numbers (see Fine-tuned local model below). Speed depends on whether Ollama uses your GPU: about 8 seconds per answer on an Intel Arc laptop GPU, minutes on CPU.

`recall chat` keeps the index and the model loaded, so you just type questions. Inside it, `/show N` prints the passage behind source [N], `/good` and `/bad [correction]` mark the last answer, and `/quiz [topic]` starts a quiz. The quiz shows a passage from your notes first, then asks a question on it and checks your answer against that passage, which is printed again so you can check the check. Set `RECALL_LOCAL_MODEL` for the default answer model and `RECALL_QUIZ_MODEL` for a stronger model to write and check quiz questions. Paths listed in `.recall/exclude.txt` are never quizzed.

Every local answer and quiz attempt is appended to `.recall/log.jsonl` with the exact prompt the model saw, so answers you mark `/good`, or correct with `/bad`, can become the next training set.

The index lives in `.recall/` (git-ignored). Run `recall index` again after editing notes. Only changed notes are re-embedded.

## Fine-tuned local model

The base `qwen3:1.7b` is fast but unreliable at reading sources. `qwen3:4b-instruct` reads them well but is slower. `training/` distils the bigger model into the smaller one:

1. `make_dataset.py`: for random chunks of the notes, the 4B model writes a question, the question goes through the real hybrid search, and the 4B model's grounded, cited answer becomes the training target. Questions close to the test questions are dropped.
2. `filter_dataset.py`: drops any example that touches notes on a private exclude list, including through a retrieved passage.
3. `train_job.py`: LoRA (rank 16) on `Qwen/Qwen3-1.7B` on a Hugging Face Jobs GPU, with the loss on the answer only. The adapter is merged and converted to a GGUF file for Ollama.

123 examples, 3 epochs, 7.5 minutes on one L4 GPU, under $1. Tested on 20 questions from the author's own course notes (2 of them not answerable from the notes), with the same retrieved passages for every model:

| Model | Score | Confidently wrong | Median time |
|---|---|---|---|
| `qwen3:1.7b` | 14 / 20 | 6 | 8.5 s |
| **fine-tuned 1.7B** | **17 / 20** | 3 | **7.6 s** |
| `qwen3:4b-instruct` | 17 / 20 | 1 | 13 s |

The fine-tuned model matches the 4B model's score at the 1.7B model's speed, and stops inventing answers to questions the notes don't cover. It still makes confident mistakes, so the cited passages are still worth reading. Twenty questions is a small test, graded against answer keys taken from the notes. The trained model isn't published because it was trained on personal notes; the scripts train one on yours.

## Design decisions

- **Local embeddings, cloud generation by default.** Embedding every note is the high-volume step, so it runs locally and for free (FastEmbed, ONNX on CPU). Only the question and the few retrieved chunks go to Claude. That keeps most of the notes on the machine and the cost per question to cents.
- **Chunking with overlap.** Whole notes would bury the one relevant paragraph in a long file. Chunks of about 512 tokens with 64 tokens of overlap keep a sentence that crosses a boundary from being cut in half. The note title goes into each chunk's embedding text, so the topic stays attached to its chunks.
- **Numbered sources and forced citations.** The model is told to answer only from the sources and to say so when they don't contain the answer. The citation numbers are parsed and mapped back to file paths, and out-of-range numbers are dropped, so every claim can be checked against a real file.
- **Incremental indexing.** A manifest of SHA-256 hashes per note decides what to re-embed. The manifest is saved after each note, so an interrupted run resumes instead of starting over.
- **Retrieval is what gets measured.** Generation quality is hard to score automatically, but if retrieval misses the right note, no model can answer from it. So the eval checks retrieval with standard IR metrics, and `pytest -m slow` fails if quality drops below hit@3 = 0.9.
- **Tests run offline.** The unit tests swap the real model for a deterministic bag-of-words embedding, and the Claude client for a recording fake, so the 94 fast tests run in seconds with no network.

## Tests

```bash
pytest            # 94 fast tests, offline
pytest -m slow    # end-to-end retrieval quality with the real embedding model
```

## Next steps

- A cross-encoder reranker over the top 20 chunks, to fix questions where the right note is found but not first.
- Compare embedding models (bge-small vs bge-base vs a multilingual model for French notes) with the same eval.
- Improve retrieval on numeric facts: in the 20-question test, every model missed the same two questions, probably because search never surfaced the right passage.
- Retrain from the answer log: turn marked answers and corrections into training rows.
- PDF support.

## Stack

Python · LlamaIndex · ChromaDB · FastEmbed (`bge-small-en-v1.5`) · Claude (Anthropic SDK) · Ollama (optional) · TRL + PEFT on Hugging Face Jobs (training) · pytest

The BM25 scoring, hybrid search, local answers, chat, quiz and training pipeline were written with an AI coding assistant.

MIT licensed.
