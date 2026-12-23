"""
HyDE (Gao et al., 2022): write a passage that could answer the query, and search near it.
The passages only move the query vector. BM25 and the re-ranker never see them.
"""
from __future__ import annotations

import logging
import re

import numpy as np

logger = logging.getLogger(__name__)

PROMPT = (
    "Write one short passage, about 80 to 120 words, that could appear in a document that answers the "
    "question below. State it as fact, in the style of the document. Do not say it is hypothetical. "
    "Output only the passage.\n\nQuestion: {query}"
)


def _fit(passage: str, embedder) -> str:
    """Drop whole trailing sentences if the embedding model could not read the whole passage."""
    sentences = re.split(r"(?<=[.!?])\s+", passage)
    while len(sentences) > 1 and embedder.count_tokens(" ".join(sentences)) > embedder.max_seq_length:
        sentences.pop()
    fitted = " ".join(sentences)
    if fitted != passage:
        logger.warning("HyDE passage shortened to fit %d tokens", embedder.max_seq_length)
    return fitted


def passages(llm, embedder, query: str) -> list[str]:
    settings = llm.settings
    found = []
    for i in range(settings.hyde_passages):
        passage = _fit(llm.generate(PROMPT.format(query=query), temperature=settings.hyde_temperature,
                                    max_output_tokens=300, variant=i), embedder)
        logger.info("HyDE passage %d: %d embedding tokens", i + 1, embedder.count_tokens(passage))
        found.append(passage)
    return found


def combine(query_vector: np.ndarray, passage_vectors: np.ndarray) -> np.ndarray:
    """Normalised mean of the query vector and the passage vectors."""
    mean = np.vstack([query_vector, passage_vectors]).mean(axis=0, keepdims=True)
    return (mean / np.linalg.norm(mean)).astype(np.float32)
