"""Steps 2-4 of RAG: chunk, embed, store, and retrieve.

- Chunk: each note is cut into overlapping pieces of ~`chunk_size` tokens, so a
  long note doesn't drown its one relevant paragraph.
- Embed: every chunk becomes a vector. Similar meaning -> nearby vectors.
- Store: vectors live in a local Chroma database under `home/chroma`.
- Retrieve: the question is embedded the same way and compared with every chunk
  (cosine similarity). A BM25 keyword ranking is merged in, so exact names and
  numbers are found too.

A manifest (`home/manifest.json`, note path -> content hash) makes re-indexing
incremental: only new or edited notes are embedded again.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore

from recall.bm25 import bm25_scores, build_index, tokenize
from recall.loader import Note

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RRF_K = 60  # the usual value: stops the very top ranks from dominating
POOL = 50  # how many results each search contributes


@dataclass(frozen=True)
class Hit:
    path: str
    title: str
    text: str
    score: float  # cosine similarity, higher is closer


@dataclass(frozen=True)
class SyncReport:
    added: int
    updated: int
    removed: int
    unchanged: int


def default_embed_model() -> BaseEmbedding:
    # Runs locally on CPU via ONNX; downloads ~130 MB the first time.
    from llama_index.embeddings.fastembed import FastEmbedEmbedding

    return FastEmbedEmbedding(model_name=DEFAULT_EMBED_MODEL)


class NoteIndex:
    def __init__(
        self,
        home: Path | str,
        embed_model: BaseEmbedding | None = None,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ):
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        self._manifest_path = self.home / "manifest.json"
        self._manifest: dict[str, str] = (
            json.loads(self._manifest_path.read_text(encoding="utf-8"))
            if self._manifest_path.exists()
            else {}
        )
        client = chromadb.PersistentClient(
            path=str(self.home / "chroma"), settings=Settings(anonymized_telemetry=False)
        )
        self._collection = client.get_or_create_collection(
            "notes", metadata={"hnsw:space": "cosine"}
        )
        self._embed_model = embed_model or default_embed_model()
        self._index = VectorStoreIndex.from_vector_store(
            ChromaVectorStore(chroma_collection=self._collection),
            embed_model=self._embed_model,
        )
        self._splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def sync(self, notes: list[Note]) -> SyncReport:
        current = {n.path: n for n in notes}
        added = updated = unchanged = 0

        removed = [p for p in self._manifest if p not in current]
        for path in removed:
            self._index.delete_ref_doc(path)
            del self._manifest[path]

        for path, n in current.items():
            old_sha = self._manifest.get(path)
            if old_sha == n.sha:
                unchanged += 1
                continue
            if old_sha is None:
                added += 1
            else:
                updated += 1
                self._index.delete_ref_doc(path)
            self._insert(n)
            self._manifest[path] = n.sha
            self._save_manifest()  # after each note, so an interrupted run resumes

        self._save_manifest()
        return SyncReport(added, updated, len(removed), unchanged)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if self.chunk_count() == 0:
            return []
        stored = self._collection.get(include=["documents", "metadatas", "embeddings"])
        chunks = dict(zip(stored["ids"], stored["documents"]))
        meta = dict(zip(stored["ids"], stored["metadatas"]))

        similarity = dict(zip(stored["ids"], self._similarities(query, stored["embeddings"])))
        lengths = {i: len(tokenize(text)) for i, text in chunks.items()}
        keyword = bm25_scores(query, build_index(chunks), lengths)

        # Reciprocal rank fusion: the two scores aren't on the same scale, so
        # combine positions instead. High in either list is good, in both is best.
        fused: dict[str, float] = {}
        for scores in (similarity, keyword):
            best = sorted(scores, key=scores.get, reverse=True)[:POOL]
            for rank, i in enumerate(best, start=1):
                fused[i] = fused.get(i, 0.0) + 1 / (RRF_K + rank)

        return [
            Hit(
                path=meta[i]["path"],
                title=meta[i]["title"],
                text=chunks[i],
                score=max(0.0, min(1.0, similarity[i])),
            )
            for i in sorted(fused, key=fused.get, reverse=True)[:k]
        ]

    def _similarities(self, query: str, embeddings) -> list[float]:
        q = np.asarray(self._embed_model.get_query_embedding(query))
        m = np.asarray(embeddings)
        norms = np.linalg.norm(m, axis=1) * np.linalg.norm(q)
        return (m @ q / np.where(norms == 0, 1, norms)).tolist()

    def all_chunks(self) -> list[tuple[str, str, str]]:
        """Every chunk as (path, title, text): for picking random quiz passages."""
        stored = self._collection.get(include=["documents", "metadatas"])
        return [(m["path"], m["title"], t) for t, m in zip(stored["documents"], stored["metadatas"])]

    def chunk_count(self) -> int:
        return self._collection.count()

    def _insert(self, n: Note) -> None:
        doc = Document(
            id_=n.path,
            text=n.text,
            metadata={"path": n.path, "title": n.title},
            # the title helps the embedding find the note; the path is just bookkeeping
            excluded_embed_metadata_keys=["path"],
        )
        self._index.insert_nodes(self._splitter.get_nodes_from_documents([doc]))

    def _save_manifest(self) -> None:
        self._manifest_path.write_text(json.dumps(self._manifest, indent=1), encoding="utf-8")
