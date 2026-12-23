"""The root agent's endpoints run on the same pipeline."""
import importlib

from fastapi.testclient import TestClient

from services.retrieval import pipeline
from services.storage.document_store import DocumentStore
from tests.conftest import make_settings


def test_root_agent_query_upload_and_status(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    service = pipeline.SearchService(make_settings(tmp_path / "data"))
    service.rebuild()
    monkeypatch.setattr(pipeline, "_service", service)
    monkeypatch.chdir(tmp_path)  # memory.json, uploads/ and the legacy store are relative paths
    monkeypatch.setenv("USE_RETRIEVER_API", "false")
    api = importlib.import_module("services.root_agent.api")
    from services.root_agent import router
    monkeypatch.setattr(router.search_agent, "use_api", False)
    monkeypatch.setattr(router.doc_agent, "store", DocumentStore(str(service.settings.documents_path)))
    monkeypatch.setattr(api, "doc_agent", router.doc_agent)
    monkeypatch.setattr(api, "UPLOAD_DIR", str(tmp_path))
    with TestClient(api.app) as client:
        answer = client.post("/query", json={"user_id": "u", "session_id": "s", "text": "search waterfall model"}).json()
        assert answer["result"]["search_results"][0]["document_id"] == "water"
        assert "waterfall" in answer["result"]["answer"]
        upload = client.post("/upload_file", files={"file": ("kites.txt", b"Kites fly on wind.", "text/plain")}).json()
        assert upload["ingest_result"]["status"] == "ok"
        assert client.get("/index_status").json()["document_count"] == 4
