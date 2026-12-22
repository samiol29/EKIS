import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.retriever_api import create_app
from services.retrieval.config import Settings
from services.retrieval.index import IndexMismatchError
from services.retrieval.pipeline import SearchService
from services.storage.document_store import DocumentStore
from tests.conftest import DOCS, make_settings


def edit_documents(settings, change):
    records = json.loads(settings.documents_path.read_text())
    change(records)
    settings.documents_path.write_text(json.dumps(records))


def test_document_store_methods_are_inside_the_class(settings):
    store = DocumentStore(str(settings.documents_path))
    assert store.get_document("water")["filename"] == "waterfall.pdf"
    assert store.get_document("nope") == {}
    assert {d["id"] for d in store.all_documents()} == {"water", "attn", "privacy"}


def test_document_store_does_not_overwrite_another_writers_documents(settings):
    first, second = DocumentStore(str(settings.documents_path)), DocumentStore(str(settings.documents_path))
    a = first.add_document("one", "one.txt")
    b = second.add_document("two", "two.txt")
    ids = {d["id"] for d in DocumentStore(str(settings.documents_path)).all_documents()}
    assert {a, b} <= ids


@pytest.mark.parametrize("change, message", [
    (lambda r: r.append({"id": "new", "text": "extra"}), "1 not indexed"),
    (lambda r: r.pop(), "1 no longer present"),
    (lambda r: r[0].update(text="something else"), "1 changed"),
])
def test_load_refuses_documents_that_differ(service, settings, change, message):
    edit_documents(settings, change)
    with pytest.raises(IndexMismatchError, match=message):
        SearchService(settings).load()


@pytest.mark.parametrize("key, value", [
    ("embedding_model", "another-model"),
    ("chunk_ids", ["x"]),
    ("chunker", {"mode": "other"}),
])
def test_load_refuses_a_manifest_that_disagrees(service, settings, key, value):
    path = settings.index_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest[key] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(IndexMismatchError):
        SearchService(settings).load()


def test_load_refuses_tampered_files(service, settings):
    np.save(settings.index_dir / "embeddings.npy", service._index.vectors[:-1])
    with pytest.raises(IndexMismatchError, match="Counts differ"):
        SearchService(settings).load()


def test_load_refuses_a_missing_index(settings):
    with pytest.raises(IndexMismatchError, match="No index"):
        SearchService(settings).load()


def test_build_will_not_replace_a_folder_it_did_not_create(settings):
    settings.index_dir.mkdir()
    (settings.index_dir / "precious.txt").write_text("keep me")
    with pytest.raises(RuntimeError, match="not an EKIS index"):
        SearchService(settings).rebuild()
    assert (settings.index_dir / "precious.txt").read_text() == "keep me"


def test_api_refuses_to_start_on_a_mismatch(service, settings):
    edit_documents(settings, lambda r: r.pop())
    with pytest.raises(IndexMismatchError):
        with TestClient(create_app(settings)):
            pass


def test_add_and_remove_keep_index_and_documents_together(service, settings):
    new = service.add_document("Penguins huddle to keep warm in Antarctica.", {"filename": "penguins.txt"})
    assert service.search("how do penguins stay warm", top_k=1)[0].doc_id == new
    SearchService(settings).load()
    assert service.remove_document(new)
    assert new not in {r.doc_id for r in service.search("penguins", top_k=10)}
    SearchService(settings).load()


def test_failed_index_write_restores_documents(service, settings, monkeypatch):
    before = settings.documents_path.read_bytes()
    def fail(*args):
        raise OSError("disk full")
    monkeypatch.setattr("services.retrieval.pipeline.save_index", fail)
    with pytest.raises(OSError):
        service.add_document("new text", {"filename": "n.txt"})
    assert settings.documents_path.read_bytes() == before


def many(tmp_path, **changes):
    records = [{"id": f"d{i:02}", "text": f"Note {i} about software testing and release {i}."} for i in range(30)]
    built = SearchService(make_settings(tmp_path, records, **changes))
    built.rebuild()
    return built


def test_top_k_does_not_change_the_ranking(tmp_path):
    service = many(tmp_path, candidate_pool=20, rerank_depth=10)
    long = [r.chunk_id for r in service.search("software release", top_k=20)]
    for k in (1, 3, 7, 15):
        assert [r.chunk_id for r in service.search("software release", top_k=k)] == long[:k]


def test_pool_and_depth_limit_the_candidates(tmp_path):
    service = many(tmp_path, candidate_pool=12, rerank_depth=5)
    results = service.search("software release", top_k=30, method="vector")
    assert len(results) == 12
    assert [r.scores["rerank"] is not None for r in results] == [True] * 5 + [False] * 7


def test_cache_and_debug_are_off_by_default(monkeypatch, tmp_path):
    for name in ("EKIS_CACHE", "EKIS_DEBUG_ENABLED"):
        monkeypatch.delenv(name, raising=False)
    assert Settings().cache is False and Settings().debug is False


@pytest.mark.parametrize("enabled", [False, True])
def test_debug_files_only_when_asked(tmp_path, enabled):
    settings = make_settings(tmp_path, debug=enabled)
    SearchService(settings).rebuild()
    with TestClient(create_app(settings)) as client:
        client.post("/v1/search", json={"query": "waterfall"})
    assert (tmp_path / "retriever_debug").exists() is enabled


def test_api_endpoints(service, settings):
    with TestClient(create_app(settings)) as client:
        assert client.get("/v1/health").json() == {"status": "ok", "loaded_docs": 3}
        body = client.post("/v1/search", json={"query": "waterfall model", "top_k": 2}).json()
        top = body["results"][0]
        assert top["id"] == "water" and top["rank"] == 1 and top["chunk_id"].startswith("water:")
        assert top["excerpt"].startswith("The waterfall model")
        assert top["score"] == top["scores"]["rerank"] and top["scores"]["vector"] is not None
        assert client.get("/v1/doc/water").json()["metadata"]["filename"] == "waterfall.pdf"
        assert client.get("/v1/doc/none").status_code == 404
        assert client.get("/metrics").status_code == 200
        filtered = client.post("/v1/search", json={"query": "waterfall", "filters": {"kind": "policy"}}).json()
        assert {r["id"] for r in filtered["results"]} == {"privacy"}
        assert client.post("/v1/reindex").json()["status"] == "no_pdfs_found"


def test_ingest_cannot_write_outside_uploads(service, settings, monkeypatch):
    monkeypatch.setattr("api.retriever_api.extract_text_from_pdf_file", lambda path: "Uploaded text about kites.")
    with TestClient(create_app(settings)) as client:
        response = client.post("/v1/ingest", files={"file": ("../escape.pdf", b"%PDF", "application/pdf")})
    assert response.status_code == 200
    assert (settings.uploads_dir / "escape.pdf").exists()
    assert not (settings.data_dir / "escape.pdf").exists()
    SearchService(settings).load()


def test_search_works_with_a_long_document(tmp_path):
    long = {"id": "long", "text": "The waterfall model has sequential phases. " * 400, "metadata": {"filename": "long.pdf"}}
    built = SearchService(make_settings(tmp_path, DOCS + [long]))
    built.rebuild()
    assert "long" in {r.doc_id for r in built.search("waterfall phases", top_k=5)}
