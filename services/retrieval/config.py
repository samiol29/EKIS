"""All retrieval settings, read from the environment. See docs/DESIGN.md section 6."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    return default if value is None else value.strip().lower() in ("1", "true", "yes", "on")


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _data_dir() -> Path:
    return Path(os.getenv("EKIS_DATA_DIR", "storage"))


@dataclass
class Settings:
    data_dir: Path = field(default_factory=_data_dir)
    documents_path: Path = field(default_factory=lambda: Path(os.getenv("DOCUMENTS_JSON", _data_dir() / "documents.json")))
    index_dir: Path = field(default_factory=lambda: Path(os.getenv("EKIS_INDEX_DIR", _data_dir() / "index")))
    uploads_dir: Path = field(default_factory=lambda: Path(os.getenv("EKIS_UPLOADS_DIR", "uploads")))

    embedding_model: str = field(default_factory=lambda: os.getenv("EKIS_EMBEDDING_MODEL", "sentence-transformers/all-mpnet-base-v2"))
    reranker_model: str = field(default_factory=lambda: os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))

    chunker: str = field(default_factory=lambda: os.getenv("EKIS_CHUNKER", "semantic"))
    chunk_max_tokens: int = field(default_factory=lambda: _int("EKIS_CHUNK_MAX_TOKENS", 320))
    chunk_overlap_tokens: int = field(default_factory=lambda: _int("EKIS_CHUNK_OVERLAP_TOKENS", 50))
    chunk_min_tokens: int = field(default_factory=lambda: _int("EKIS_CHUNK_MIN_TOKENS", 80))
    chunk_breakpoint_percentile: int = field(default_factory=lambda: _int("EKIS_CHUNK_BREAKPOINT_PERCENTILE", 10))

    chunk_breakpoint_window: int = field(default_factory=lambda: _int("EKIS_CHUNK_BREAKPOINT_WINDOW", 3))

    vector: bool = field(default_factory=lambda: _flag("EKIS_VECTOR", True))
    bm25: bool = field(default_factory=lambda: _flag("EKIS_BM25", True))
    rrf_k: int = field(default_factory=lambda: _int("EKIS_RRF_K", 60))

    bm25_k1: float = field(default_factory=lambda: _float("EKIS_BM25_K1", 1.2))
    bm25_b: float = field(default_factory=lambda: _float("EKIS_BM25_B", 0.75))

    rerank: bool = field(default_factory=lambda: _flag("EKIS_RERANK", True))
    candidate_pool: int = field(default_factory=lambda: _int("EKIS_CANDIDATE_POOL", 100))
    rerank_depth: int = field(default_factory=lambda: _int("EKIS_RERANK_DEPTH", 50))
    max_chunks_per_doc: int = field(default_factory=lambda: _int("EKIS_MAX_CHUNKS_PER_DOC", 3))

    llm: bool = field(default_factory=lambda: _flag("EKIS_LLM", True))
    llm_model: str = field(default_factory=lambda: os.getenv("EKIS_LLM_MODEL", "gemini-3.5-flash-lite"))
    llm_timeout: float = field(default_factory=lambda: _float("EKIS_LLM_TIMEOUT_S", 10))
    llm_cache: bool = field(default_factory=lambda: _flag("EKIS_LLM_CACHE", True))
    hyde: bool = field(default_factory=lambda: _flag("EKIS_HYDE", False))
    hyde_passages: int = field(default_factory=lambda: _int("EKIS_HYDE_PASSAGES", 1))
    hyde_temperature: float = field(default_factory=lambda: _float("EKIS_HYDE_TEMPERATURE", 0.0))
    rewrite: bool = field(default_factory=lambda: _flag("EKIS_REWRITE", False))

    guard: bool = field(default_factory=lambda: _flag("EKIS_GUARD", True))
    answer_chunks: int = field(default_factory=lambda: _int("EKIS_ANSWER_CHUNKS", 5))

    cache: bool = field(default_factory=lambda: _flag("EKIS_CACHE", False))
    cache_ttl: int = field(default_factory=lambda: _int("CACHE_TTL_SECONDS", 300))
    debug: bool = field(default_factory=lambda: _flag("EKIS_DEBUG_ENABLED", False))

    def __post_init__(self):
        for name in ("candidate_pool", "rerank_depth", "max_chunks_per_doc", "chunk_breakpoint_window",
                     "hyde_passages", "rrf_k", "answer_chunks"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if not (self.vector or self.bm25):
            raise ValueError("EKIS_VECTOR and EKIS_BM25 cannot both be off")
        if self.hyde_passages > 1 and self.hyde_temperature <= 0:
            raise ValueError("more than one HyDE passage needs EKIS_HYDE_TEMPERATURE above 0")
        if self.llm_timeout <= 0:
            raise ValueError("EKIS_LLM_TIMEOUT_S must be above 0")
        if self.chunker not in ("semantic", "fixed"):
            raise ValueError("EKIS_CHUNKER must be 'semantic' or 'fixed'")
        if not 0 <= self.chunk_overlap_tokens < self.chunk_max_tokens // 2:
            raise ValueError("chunk overlap must be less than half the chunk size")
