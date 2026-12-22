"""Cross-encoder re-ranking over full chunks."""
from __future__ import annotations

import logging
from functools import lru_cache

from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _model(name: str) -> CrossEncoder:
    return CrossEncoder(name)


class Reranker:
    def __init__(self, model_name: str):
        self.model = _model(model_name)
        self.tokenizer = self.model.tokenizer
        self.limit = int(self.model.max_length)

    def _tokens(self, *texts: str) -> int:
        return len(self.tokenizer(*texts, truncation=False, verbose=False)["input_ids"])

    def fit_query(self, query: str, passages: list[str]) -> str:
        """Shorten an over-long query so that no passage is ever cut."""
        longest = max(passages, key=self._tokens)
        if self._tokens(query, longest) <= self.limit:
            return query
        ids = self.tokenizer(query, add_special_tokens=False, verbose=False)["input_ids"]
        keep = self.limit - self._tokens("", longest)
        while keep > 0:
            shorter = self.tokenizer.decode(ids[:keep])
            if self._tokens(shorter, longest) <= self.limit:
                logger.warning("Query shortened from %d to %d tokens for re-ranking", len(ids), keep)
                return shorter
            keep -= 1
        logger.warning("A passage alone exceeds the re-ranker limit; the model will truncate it")
        return query

    def scores(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        query = self.fit_query(query, passages)
        return [float(s) for s in self.model.predict([(query, p) for p in passages], show_progress_bar=False)]
