"""The embedding model, its tokenizer and its limit."""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _model(name: str) -> SentenceTransformer:
    return SentenceTransformer(name)


class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = _model(model_name)
        self.tokenizer = self.model.tokenizer
        self.max_seq_length = int(self.model.max_seq_length)
        self.dim = int(self.encode(["dimension probe"]).shape[1])

    def count_tokens(self, text: str) -> int:
        """Tokens the model would see, special tokens included, without truncation."""
        return len(self.tokenizer(text, truncation=False, verbose=False)["input_ids"])

    def encode(self, texts: list[str]) -> np.ndarray:
        """Unit vectors, so that inner product is cosine similarity."""
        vectors = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        if self.count_tokens(query) > self.max_seq_length:
            logger.warning("Query is longer than %d tokens; the model reads only the start", self.max_seq_length)
        return self.encode([query])
