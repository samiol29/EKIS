"""BM25 keyword search over the same chunks as vector search (bm25s, Lucene variant)."""
from __future__ import annotations

import bm25s
import Stemmer

_STEMMER = Stemmer.Stemmer("english")


def tokenize(texts: list[str]) -> list[list[str]]:
    """Lower-case words of two or more characters, English stopwords removed, then stemmed."""
    return bm25s.tokenize(texts, stopwords="english", stemmer=_STEMMER, return_ids=False, show_progress=False)


def fingerprint(k1: float, b: float) -> dict:
    return {"variant": "lucene", "k1": k1, "b": b, "stemmer": "english", "stopwords": "english"}


class BM25Index:
    """Rebuilt from the chunks whenever they change; bm25s has no incremental update."""

    def __init__(self, texts: list[str], ids: list[str], k1: float, b: float):
        self.ids = ids
        tokens = tokenize(texts) if texts else []
        self.model = None
        if any(tokens):
            self.model = bm25s.BM25(method="lucene", k1=k1, b=b)
            self.model.index(tokens, show_progress=False)

    def __len__(self) -> int:
        return len(self.ids)

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """(row, score) for rows that share a word with the query, best first, ties by ID."""
        if self.model is None:
            return []
        words = [w for w in tokenize([query])[0] if w in self.model.vocab_dict]
        if not words:
            return []
        scores = self.model.get_scores(words)
        hits = [(row, float(s)) for row, s in enumerate(scores) if s > 0]
        hits.sort(key=lambda h: (-h[1], self.ids[h[0]]))
        return hits[:top_k]
