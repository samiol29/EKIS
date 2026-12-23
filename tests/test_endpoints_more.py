import importlib
import shutil

from fastapi.testclient import TestClient

import api.retriever_api as retriever_api
from services.retrieval import pipeline
from services.storage.retriever import retrieve
from tests.conftest import ROOT


def test_reindex_reads_real_pdfs_and_backs_up_the_old_store(service, settings):
    settings.uploads_dir.mkdir()
    shutil.copy(ROOT / "uploads" / "sample_test_document.pdf", settings.uploads_dir)
    with TestClient(retriever_api.create_app(settings)) as client:
        body = client.post("/v1/reindex").json()
        assert body["status"] == "success" and body["docs_ingested"] == 1 and body["id_map_len"] >= 1
        top = client.post("/v1/search", json={"query": "waterfall model"}).json()["results"][0]
        assert top["metadata"]["filename"] == "sample_test_document.pdf"
    assert list((settings.data_dir / "backups").glob("documents.json.backup.*"))
    pipeline.SearchService(settings).load()


def test_api_key_is_enforced_when_set(service, settings, monkeypatch):
    monkeypatch.setattr(retriever_api, "API_KEY", "test-only")
    with TestClient(retriever_api.create_app(settings)) as client:
        assert client.get("/v1/health").status_code == 401
        assert client.get("/v1/health", headers={"Authorization": "Bearer wrong"}).status_code == 403
        assert client.get("/v1/health", headers={"Authorization": "Bearer test-only"}).status_code == 200


def test_agent_query_endpoint_and_retrieve(service, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "_service", service)
    monkeypatch.chdir(tmp_path)  # memory.json is a relative path
    module = importlib.import_module("services.root_agent.api_agent")
    from services.root_agent import router
    monkeypatch.setattr(router.search_agent, "use_api", False)
    with TestClient(module.app) as client:
        body = client.post("/v1/agent/query", json={"session_id": "s", "user_id": "u", "text": "search waterfall"}).json()
    assert body["result"]["search_results"][0]["document_id"] == "water"
    found = retrieve("waterfall model", filetype=".pdf", min_score=0.5)
    assert found["results"][0]["doc_id"] == "water" and found["results"][0]["chunk_id"] == "water:0"
