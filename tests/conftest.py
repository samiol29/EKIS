"""Tests use temporary data and local models only. Nothing under storage/ or uploads/ is written."""
import json
from pathlib import Path

import pytest

from services.retrieval.config import Settings
from services.retrieval.pipeline import SearchService

ROOT = Path(__file__).resolve().parent.parent

DOCS = [
    {"id": "water", "text": "The waterfall model is a sequential software process. Requirements come before design.",
     "metadata": {"filename": "waterfall.pdf", "kind": "process"}},
    {"id": "attn", "text": "Self-attention lets each token attend to every other token in the sequence.",
     "metadata": {"filename": "attention.pdf", "kind": "model"}},
    {"id": "privacy", "text": "Data residency rules say where customer records may be stored.",
     "metadata": {"filename": "privacy.pdf", "kind": "policy"}},
]


def make_settings(directory: Path, records=DOCS, **changes) -> Settings:
    path = directory / "documents.json"
    if records is not None:
        path.write_text(json.dumps(records), encoding="utf-8")
    return Settings(data_dir=directory, documents_path=path, index_dir=directory / "index",
                    uploads_dir=directory / "uploads", **changes)


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch):
    """Tests never see the API key or LLM settings, so they cannot make a real call."""
    monkeypatch.setenv("EKIS_ENV_FILE", "")
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "EKIS_HYDE", "EKIS_REWRITE", "EKIS_LLM"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path)


@pytest.fixture
def service(settings):
    built = SearchService(settings)
    built.rebuild()
    return built
