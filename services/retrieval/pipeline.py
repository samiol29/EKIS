"""The one search path used by the retriever API and the agents."""
from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path

from . import documents as docs
from .config import Settings
from .embeddings import Embedder
from .index import Index, IndexMismatchError, build_index, load_index, save_index

logger = logging.getLogger(__name__)


@dataclass
class Result:
    rank: int
    doc_id: str
    chunk_id: str
    score: float
    scores: dict
    text: str
    title: str
    section: str
    metadata: dict


class SearchService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self._lock = threading.RLock()
        self._embedder = None
        self._reranker = None
        self._index: Index | None = None
        self._records: dict[str, dict] = {}
        self._stamp = None
        self.version = 0

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder(self.settings.embedding_model)
        return self._embedder

    @property
    def reranker(self):
        if self._reranker is None:
            from .rerank import Reranker
            self._reranker = Reranker(self.settings.reranker_model)
        return self._reranker

    def _manifest_stamp(self):
        manifest = Path(self.settings.index_dir) / "manifest.json"
        return manifest.stat().st_mtime_ns if manifest.exists() else None

    def _use(self, records, index):
        self._records = {r["id"]: r for r in records}
        self._index = index
        self._stamp = self._manifest_stamp()
        self.version += 1

    def load(self) -> "SearchService":
        """Raises IndexMismatchError if the index does not match documents.json."""
        with self._lock:
            records = docs.load_documents(self.settings.documents_path)
            self._use(records, load_index(records, self.settings, self.embedder))
        return self

    def refresh(self) -> None:
        """Pick up an index rebuilt by another process."""
        with self._lock:
            if self._index is None or self._stamp != self._manifest_stamp():
                self.load()

    def rebuild(self) -> None:
        with self._lock:
            records = docs.load_documents(self.settings.documents_path)
            index = build_index(records, self.settings, self.embedder)
            save_index(index, self.settings, self.embedder)
            self._use(records, index)

    def replace_documents(self, records: list[dict]) -> None:
        """Write documents and index together; restore the old documents if indexing fails."""
        with self._lock:
            try:
                previous = load_index(docs.load_documents(self.settings.documents_path), self.settings, self.embedder)
            except IndexMismatchError:
                previous = None
            path = Path(self.settings.documents_path)
            before = path.read_bytes() if path.exists() else None
            index = build_index(records, self.settings, self.embedder, previous)
            docs.save_documents(path, records)
            try:
                save_index(index, self.settings, self.embedder)
            except Exception:
                if before is not None:
                    path.write_bytes(before)
                raise
            self._use(records, index)

    def add_document(self, text: str, metadata: dict, filename: str | None = None) -> str:
        if not (text or "").strip():
            raise ValueError("Document has no text")
        with self._lock:
            record = {"id": str(uuid.uuid4()), "text": text, "metadata": metadata}
            if filename:
                record["filename"] = filename
            self.replace_documents(docs.load_documents(self.settings.documents_path) + [record])
            return record["id"]

    def remove_document(self, doc_id: str) -> bool:
        with self._lock:
            records = docs.load_documents(self.settings.documents_path)
            kept = [r for r in records if r["id"] != doc_id]
            if len(kept) == len(records):
                return False
            self.replace_documents(kept)
            return True

    def document(self, doc_id: str) -> dict | None:
        self.refresh()
        return self._records.get(doc_id)

    def status(self) -> dict:
        self.refresh()
        return {"documents": len(self._records), "chunks": len(self._index.chunks), "vectors": self._index.faiss_index.ntotal}

    def _matches(self, row: int, filters: dict) -> bool:
        metadata = docs.metadata_of(self._records[self._index.chunks[row].doc_id])
        return all(metadata.get(k) == v for k, v in filters.items())

    def _vector_candidates(self, query: str, filters) -> list[tuple[int, float]]:
        """(chunk row, cosine). The pool size never depends on top_k."""
        total = len(self._index.chunks)
        if not total:
            return []
        wanted = total if filters else min(self.settings.candidate_pool, total)
        scores, rows = self._index.faiss_index.search(self.embedder.encode_query(query), wanted)
        hits = []
        for row, score in zip(rows[0], scores[0]):
            if not filters or self._matches(row, filters):
                hits.append((int(row), float(score)))
        hits.sort(key=lambda h: (-h[1], self._index.chunks[h[0]].chunk_id))
        return hits[: self.settings.candidate_pool]

    def _bm25_candidates(self, query: str, filters) -> list[tuple[int, float]]:
        """(chunk row, BM25 score), from the same pool size as vector search."""
        total = len(self._index.chunks)
        hits = self._index.bm25.search(query, total if filters else self.settings.candidate_pool)
        if filters:
            hits = [h for h in hits if self._matches(h[0], filters)]
        return hits[: self.settings.candidate_pool]

    def search(self, query: str, top_k: int = 10, filters: dict | None = None, use_rerank: bool = True,
               method: str = "vector") -> list[Result]:
        """`method` picks one search. Fusing the two is Stage 6 of docs/DESIGN.md."""
        if method not in ("vector", "bm25"):
            raise ValueError("method must be 'vector' or 'bm25'")
        if not (query or "").strip():
            return []
        with self._lock:
            self.refresh()
            find = self._vector_candidates if method == "vector" else self._bm25_candidates
            chunks = self._index.chunks
            empty = {"vector": None, "bm25": None, "rerank": None}
            ranked = [(row, s, {**empty, method: s}) for row, s in find(query, filters)]
            if use_rerank and self.settings.rerank and ranked:
                head = ranked[: self.settings.rerank_depth]
                scores = self.reranker.scores(query, [chunks[row].embed_text for row, _, _ in head])
                head = [(row, s, {**parts, "rerank": s}) for (row, _, parts), s in zip(head, scores)]
                head.sort(key=lambda h: (-h[1], chunks[h[0]].chunk_id))
                ranked = head + ranked[self.settings.rerank_depth:]

            results, per_doc = [], {}
            for row, score, parts in ranked:
                chunk = chunks[row]
                per_doc[chunk.doc_id] = per_doc.get(chunk.doc_id, 0) + 1
                if per_doc[chunk.doc_id] > self.settings.max_chunks_per_doc:
                    continue
                results.append(Result(len(results) + 1, chunk.doc_id, chunk.chunk_id, score, parts, chunk.text,
                                      chunk.title, chunk.section, docs.metadata_of(self._records[chunk.doc_id])))
                if len(results) >= top_k:
                    break
            return results


_service: SearchService | None = None
_service_lock = threading.Lock()


def get_service() -> SearchService:
    """Shared instance, so each process loads the models once."""
    global _service
    with _service_lock:
        if _service is None:
            _service = SearchService()
        return _service
