"""Build, save, load and verify the chunk index. A mismatch is an error, never a fallback."""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np

from .bm25 import BM25Index, fingerprint as bm25_fingerprint
from .chunking import Chunk, chunk_document, settings_fingerprint
from .documents import document_hash

FORMAT_VERSION = 1


class IndexMismatchError(RuntimeError):
    def __init__(self, reason: str):
        super().__init__(f"{reason}. Rebuild with: python -m services.retrieval build")


@dataclass
class Index:
    chunks: list[Chunk]
    vectors: np.ndarray
    faiss_index: "faiss.Index"
    doc_hashes: dict[str, str]
    bm25: BM25Index


def _faiss(vectors: np.ndarray, dim: int):
    index = faiss.IndexFlatIP(dim)
    if len(vectors):
        index.add(vectors)
    return index


def _bm25(chunks, settings) -> BM25Index:
    return BM25Index([c.embed_text for c in chunks], [c.chunk_id for c in chunks], settings.bm25_k1, settings.bm25_b)


def build_index(records, settings, embedder, previous: Index | None = None) -> Index:
    """`previous` must have been verified against the same settings; unchanged documents are reused."""
    chunks, rows = [], []
    for record in records:
        digest = document_hash(record)
        if previous and previous.doc_hashes.get(record["id"]) == digest:
            keep = [i for i, c in enumerate(previous.chunks) if c.doc_id == record["id"]]
            chunks += [previous.chunks[i] for i in keep]
            rows.append(previous.vectors[keep])
        else:
            new = chunk_document(record, settings, embedder)
            chunks += new
            if new:
                rows.append(embedder.encode([c.embed_text for c in new]))
    vectors = np.vstack(rows).astype(np.float32) if rows else np.zeros((0, embedder.dim), np.float32)
    return Index(chunks, vectors, _faiss(vectors, embedder.dim), {r["id"]: document_hash(r) for r in records},
                 _bm25(chunks, settings))


def _chunk_lines(chunks) -> str:
    return "".join(json.dumps(asdict(c), ensure_ascii=False) + "\n" for c in chunks)


def save_index(index: Index, settings, embedder) -> None:
    target = Path(settings.index_dir)
    if target.exists() and any(target.iterdir()) and not (target / "manifest.json").exists():
        raise RuntimeError(f"{target} is not an EKIS index; refusing to replace it")
    tmp, old = target.with_name(target.name + ".tmp"), target.with_name(target.name + ".old")
    for stale in (tmp, old):
        shutil.rmtree(stale, ignore_errors=True)
    tmp.mkdir(parents=True)
    lines = _chunk_lines(index.chunks)
    (tmp / "chunks.jsonl").write_text(lines, encoding="utf-8")
    np.save(tmp / "embeddings.npy", index.vectors)
    faiss.write_index(index.faiss_index, str(tmp / "vectors.faiss"))
    manifest = {
        "format_version": FORMAT_VERSION,
        "embedding_model": embedder.model_name,
        "max_seq_length": embedder.max_seq_length,
        "dimension": embedder.dim,
        "chunker": settings_fingerprint(settings),
        "bm25": bm25_fingerprint(settings.bm25_k1, settings.bm25_b),
        "chunk_ids": [c.chunk_id for c in index.chunks],
        "chunks_sha256": hashlib.sha256(lines.encode("utf-8")).hexdigest(),
        "documents": index.doc_hashes,
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    if target.exists():
        target.rename(old)
    tmp.rename(target)
    shutil.rmtree(old, ignore_errors=True)


def load_index(records, settings, embedder) -> Index:
    """Load and check the saved index against the settings and documents.json."""
    directory = Path(settings.index_dir)
    if not (directory / "manifest.json").exists():
        raise IndexMismatchError(f"No index at {directory}")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    expected = {
        "format_version": FORMAT_VERSION,
        "embedding_model": embedder.model_name,
        "max_seq_length": embedder.max_seq_length,
        "dimension": embedder.dim,
        "chunker": settings_fingerprint(settings),
        "bm25": bm25_fingerprint(settings.bm25_k1, settings.bm25_b),
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise IndexMismatchError(f"Index {key} is {manifest.get(key)!r}, configuration needs {value!r}")

    current = {r["id"]: document_hash(r) for r in records}
    stored = manifest["documents"]
    if current != stored:
        missing = len(current.keys() - stored.keys())
        extra = len(stored.keys() - current.keys())
        changed = sum(current[k] != stored[k] for k in current.keys() & stored.keys())
        raise IndexMismatchError(
            f"documents.json differs from the index: {missing} not indexed, {extra} no longer present, {changed} changed")

    lines = (directory / "chunks.jsonl").read_text(encoding="utf-8")
    if hashlib.sha256(lines.encode("utf-8")).hexdigest() != manifest["chunks_sha256"]:
        raise IndexMismatchError("chunks.jsonl was changed after the index was built")
    chunks = [Chunk(**json.loads(line)) for line in lines.split("\n") if line]
    if [c.chunk_id for c in chunks] != manifest["chunk_ids"]:
        raise IndexMismatchError("Chunk IDs do not match the manifest")
    vectors = np.load(directory / "embeddings.npy")
    stored_faiss = faiss.read_index(str(directory / "vectors.faiss"))
    if not (len(chunks) == len(vectors) == stored_faiss.ntotal):
        raise IndexMismatchError(
            f"Counts differ: {len(chunks)} chunks, {len(vectors)} embeddings, {stored_faiss.ntotal} FAISS vectors")
    if len(chunks) and not np.allclose(stored_faiss.reconstruct_n(0, len(chunks)), vectors):
        raise IndexMismatchError("FAISS vectors differ from embeddings.npy")
    return Index(chunks, vectors, stored_faiss, stored, _bm25(chunks, settings))
