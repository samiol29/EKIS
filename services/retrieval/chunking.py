"""Split documents into chunks."""
from __future__ import annotations

from dataclasses import dataclass

from .documents import title_of


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    position: int
    start: int
    end: int
    text: str

    @property
    def embed_text(self) -> str:
        """The exact string that is embedded and keyword-indexed."""
        return f"{self.title}\n{self.text}"


def settings_fingerprint(settings) -> dict:
    return {"mode": "document"}


def chunk_document(record: dict, settings, embedder) -> list[Chunk]:
    text = (record.get("text") or "").strip()
    if not text:
        return []
    start = record["text"].index(text)
    return [Chunk(f"{record['id']}:0", record["id"], title_of(record), "", 0, start, start + len(text), text)]
