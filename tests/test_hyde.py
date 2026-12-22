"""HyDE and rewriting wiring, with a fake client. These do not show what a real model writes."""
import time
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.retriever_api import create_app
from services.retrieval.config import Settings
from services.retrieval.llm import LLM
from services.retrieval.pipeline import SearchService
from tests.conftest import make_settings

PASSAGE = "Data residency rules say where customer records may be stored and processed."


class FakeClient:
    def __init__(self, reply=PASSAGE, error=None, delay=0):
        self.prompts, self.reply, self.error, self.delay = [], reply, error, delay
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, model, contents, config):
        self.prompts.append(contents)
        time.sleep(self.delay)
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.reply)


def service_with(tmp_path, client, **changes):
    settings = make_settings(tmp_path, **changes)
    built = SearchService(settings, LLM(settings, client))
    built.rebuild()
    return built


def test_query_vector_is_the_normalised_mean_of_query_and_passage(tmp_path):
    service = service_with(tmp_path, FakeClient(), hyde=True)
    vector, steps = service.query_vector("where can records live?")
    mean = service.embedder.encode(["where can records live?", PASSAGE]).mean(axis=0)
    assert steps["hyde"] == "used" and steps["passages"] == [PASSAGE]
    assert np.allclose(vector[0], mean / np.linalg.norm(mean), atol=1e-5)


def test_passage_reaches_vector_search_only(tmp_path, monkeypatch):
    service = service_with(tmp_path, FakeClient(), hyde=True)
    seen = {"bm25": [], "rerank": []}
    real_bm25, real_scores = service._index.bm25.search, service.reranker.scores

    def bm25(query, k):
        seen["bm25"].append(query)
        return real_bm25(query, k)

    def rerank(query, passages):
        seen["rerank"].append(query)
        return real_scores(query, passages)

    monkeypatch.setattr(service._index.bm25, "search", bm25)
    monkeypatch.setattr(service.reranker, "scores", rerank)
    service.search("where can records live?", method="bm25")
    service.search("where can records live?")
    assert set(seen["bm25"]) == set(seen["rerank"]) == {"where can records live?"}


@pytest.mark.parametrize("client, message", [
    (FakeClient(error=RuntimeError("quota")), "quota"),
    (FakeClient(reply=""), "empty reply"),
    (FakeClient(delay=0.5), "no reply within"),
])
def test_failure_falls_back_to_the_plain_query(tmp_path, client, message):
    service = service_with(tmp_path, client, hyde=True, llm_timeout=0.1)
    vector, steps = service.query_vector("waterfall")
    assert steps["hyde"].startswith("failed:") and message in steps["hyde"]
    assert np.allclose(vector, service.embedder.encode_query("waterfall"))


def test_without_a_key_search_still_works(tmp_path):
    service = service_with(tmp_path, None, hyde=True)
    results, steps = service.search_with_steps("waterfall model")
    assert results[0].doc_id == "water" and "no API key" in steps["hyde"]


def test_replies_are_cached_and_failures_are_not(tmp_path):
    client = FakeClient()
    service = service_with(tmp_path, client, hyde=True)
    service.query_vector("records")
    service.query_vector("records")
    assert len(client.prompts) == 1 and service.llm.cache_hits == 1
    client.error = RuntimeError("down")
    service.query_vector("another")
    client.error = None
    assert service.query_vector("another")[1]["hyde"] == "used"


def test_rewriting_is_separate_from_hyde(tmp_path):
    client = FakeClient(reply="data residency customer records")
    service = service_with(tmp_path, client, rewrite=True)
    vector, steps = service.query_vector("where does stuff live")
    assert steps["rewrite"] == "used" and steps["hyde"] == "off" and len(client.prompts) == 1
    assert np.allclose(vector, service.embedder.encode_query("data residency customer records"))


def test_long_passage_is_shortened_to_what_the_model_reads(tmp_path):
    service = service_with(tmp_path, FakeClient(reply="Records are kept in a region. " * 120), hyde=True)
    passage = service.query_vector("records")[1]["passages"][0]
    assert passage.endswith(".") and service.embedder.count_tokens(passage) <= service.embedder.max_seq_length


def test_several_passages_need_a_temperature():
    with pytest.raises(ValueError):
        Settings(hyde_passages=2)
    assert Settings(hyde_passages=2, hyde_temperature=0.7).hyde_passages == 2


def test_api_reports_the_fallback_and_does_not_cache_it(tmp_path):
    settings = make_settings(tmp_path, hyde=True, cache=True)
    SearchService(settings).rebuild()
    with TestClient(create_app(settings)) as client:
        body = client.post("/v1/search", json={"query": "waterfall"}).json()
    assert body["query_steps"]["hyde"].startswith("failed") and body["results"]
