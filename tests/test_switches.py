"""Every setting in the README can be set from the environment, and the whole path runs without paid calls."""
import os
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from api.retriever_api import create_app
from services.retrieval.agents import Answerer
from services.retrieval.config import Settings
from services.retrieval.pipeline import SearchService
from tests.conftest import ROOT, make_settings
from tests.test_answer import claims, fakes

SWITCHES = [
    ("EKIS_VECTOR", "off", "vector", False), ("EKIS_BM25", "off", "bm25", False),
    ("EKIS_RERANK", "off", "rerank", False), ("EKIS_HYDE", "on", "hyde", True),
    ("EKIS_REWRITE", "on", "rewrite", True), ("EKIS_GUARD", "off", "guard", False),
    ("EKIS_LLM", "off", "llm", False), ("EKIS_LLM_CACHE", "off", "llm_cache", False),
    ("EKIS_LLM_MODEL", "gemini-x", "llm_model", "gemini-x"), ("EKIS_LLM_TIMEOUT_S", "25", "llm_timeout", 25.0),
    ("EKIS_HYDE_TEMPERATURE", "0.7", "hyde_temperature", 0.7), ("EKIS_ANSWER_CHUNKS", "7", "answer_chunks", 7),
    ("EKIS_CHUNKER", "fixed", "chunker", "fixed"), ("EKIS_CHUNK_MAX_TOKENS", "200", "chunk_max_tokens", 200),
    ("EKIS_CHUNK_OVERLAP_TOKENS", "20", "chunk_overlap_tokens", 20), ("EKIS_CHUNK_MIN_TOKENS", "40", "chunk_min_tokens", 40),
    ("EKIS_CHUNK_BREAKPOINT_PERCENTILE", "20", "chunk_breakpoint_percentile", 20),
    ("EKIS_CHUNK_BREAKPOINT_WINDOW", "2", "chunk_breakpoint_window", 2),
    ("EKIS_CANDIDATE_POOL", "30", "candidate_pool", 30), ("EKIS_RERANK_DEPTH", "20", "rerank_depth", 20),
    ("EKIS_RRF_K", "10", "rrf_k", 10), ("EKIS_MAX_CHUNKS_PER_DOC", "1", "max_chunks_per_doc", 1),
    ("EKIS_BM25_K1", "1.5", "bm25_k1", 1.5), ("EKIS_BM25_B", "0.5", "bm25_b", 0.5),
    ("EKIS_CACHE", "on", "cache", True), ("EKIS_DEBUG_ENABLED", "on", "debug", True),
]


@pytest.mark.parametrize("name, value, attribute, expected", SWITCHES)
def test_setting_is_read_from_the_environment(monkeypatch, name, value, attribute, expected):
    monkeypatch.setenv(name, value)
    assert getattr(Settings(), attribute) == expected


def test_pdf_to_cited_answer_end_to_end(tmp_path):
    settings = make_settings(tmp_path, records=[])
    SearchService(settings).rebuild()
    pdf = ROOT / "uploads" / "sample_test_document.pdf"
    with TestClient(create_app(settings)) as client:
        upload = client.post("/v1/ingest", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")}).json()
        chunk = f"{upload['doc_id']}:0"
        client.app.state.answerer.models = fakes(claims(("It is sequential.", [chunk])))
        body = client.post("/v1/answer", json={"query": "What is the classical waterfall model?"}).json()
    assert body["response_type"] == "answer" and body["citations"][0]["chunk_id"] == chunk


OFFLINE = """
import socket
def refuse(*args, **kwargs):
    raise AssertionError("tried to use the network")
socket.socket.connect = refuse
socket.getaddrinfo = refuse
from services.retrieval.pipeline import SearchService
service = SearchService()
service.rebuild()
top = service.search("waterfall model")[0]
assert top.doc_id == "water" and top.scores["vector"] and top.scores["bm25"] and top.scores["rerank"] is not None
print("offline ok")
"""


def test_default_search_needs_no_network_once_models_are_cached(tmp_path):
    settings = make_settings(tmp_path)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "EKIS_DATA_DIR": str(tmp_path), "PYTHONPATH": str(ROOT),
           "DOCUMENTS_JSON": str(settings.documents_path), "EKIS_INDEX_DIR": str(settings.index_dir)}
    run = subprocess.run([sys.executable, "-c", OFFLINE], env=env, cwd=tmp_path, capture_output=True, text=True,
                         timeout=300, stdin=subprocess.DEVNULL)
    assert "offline ok" in run.stdout, run.stderr[-2000:]
