"""documents.json is the source of truth. Records are kept as stored; nothing else is rewritten."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path


def load_documents(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig") as f:
        data = json.load(f)
    records = list(data.values()) if isinstance(data, dict) else data
    ids = [r.get("id") for r in records]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{path}: every document needs a unique 'id'")
    return records


def save_documents(path: Path, records: list[dict]) -> None:
    """Write through a temporary file so a crash cannot leave a half-written store."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def filename_of(record: dict) -> str:
    return (record.get("metadata") or {}).get("filename") or record.get("filename") or str(record["id"])


def metadata_of(record: dict) -> dict:
    return {**(record.get("metadata") or {}), "filename": filename_of(record)}


def title_of(record: dict) -> str:
    return Path(filename_of(record)).stem.replace("_", " ").replace("-", " ").strip()


def document_hash(record: dict) -> str:
    """Covers everything that changes the chunks: the text and the title."""
    payload = json.dumps([title_of(record), record.get("text") or ""], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
