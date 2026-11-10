import hashlib
import math
import re

import pytest
from llama_index.core.embeddings import BaseEmbedding


class BagOfWordsEmbedding(BaseEmbedding):
    """Deterministic, offline stand-in for the real embedding model.

    Hashes each word into one of 256 buckets, so texts that share words get
    similar vectors. Enough to test that retrieval returns the right note
    without downloading a model.
    """

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * 256
        for word in re.findall(r"[a-z]+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed(text)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)


@pytest.fixture
def embed():
    return BagOfWordsEmbedding(model_name="bag-of-words")
