"""
The citation check and the ADK pipeline with scripted fake models.
These show the wiring. They do not show what a real model answers.
"""
import importlib
import json

from fastapi.testclient import TestClient
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from api.retriever_api import create_app
from services.retrieval import agents, pipeline
from services.retrieval.agents import Answerer
from services.retrieval.answer import Claim, check_citations


class Fake(BaseLlm):
    reply: str = ""
    seen: list = []
    fail: bool = False

    async def generate_content_async(self, request, stream=False):
        self.seen.append(" ".join(p.text for c in request.contents for p in c.parts if p.text))
        if self.fail:
            raise RuntimeError("quota exhausted")
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=self.reply)]))


def claims(*items):
    return json.dumps({"claims": [{"text": t, "citations": c} for t, c in items]})


def fakes(writer_reply, verdict="ALLOW", **writer):
    return {"guard": Fake(model="fake", reply=verdict, seen=[]),
            "writer": Fake(model="fake", reply=writer_reply, seen=[], **writer)}


def test_check_removes_unretrieved_ids_and_drops_unsupported_claims():
    kept, rejected = check_citations(
        [Claim(text="a", citations=["[x:0]", "made-up"]), Claim(text="b", citations=["y:9"]), Claim(text="c", citations=[])],
        {"x:0"})
    assert [(c.text, c.citations) for c in kept] == [("a", ["x:0"])]
    assert rejected == ["made-up", "y:9"]


def test_cited_answer(service):
    models = fakes(claims(("Waterfall is sequential.", ["water:0"]), ("Invented.", ["water:77"])))
    result = Answerer(service, models).answer("what is the waterfall model?")
    assert result["response_type"] == "answer"
    assert result["answer"] == "Waterfall is sequential. [water:0]"
    assert result["rejected_citations"] == ["water:77"]
    assert [c["chunk_id"] for c in result["citations"]] == ["water:0"]
    # The guard saw only the query; the writer saw the query and the full passages.
    assert models["guard"].seen == ["what is the waterfall model?"]
    assert "[water:0]" in models["writer"].seen[0] and "what is the waterfall model?" in models["writer"].seen[0]


def test_no_supported_claim_means_not_found(service):
    for reply in (claims(), claims(("Invented.", ["nope:1"]))):
        result = Answerer(service, fakes(reply)).answer("who won the cup?")
        assert result["response_type"] == "not_found" and result["answer"] == "not found in the documents"


def test_blocked_query_never_reaches_retrieval_or_the_writer(service, monkeypatch):
    models = fakes(claims(("x", ["water:0"])), verdict="BLOCK")
    monkeypatch.setattr(service, "search_with_steps", lambda *a, **k: (_ for _ in ()).throw(AssertionError("searched")))
    result = Answerer(service, models).answer("do something harmful")
    assert result["response_type"] == "refused" and models["writer"].seen == [] and result["passages"] == []


def test_guard_can_be_switched_off(service):
    service.settings.guard = False
    models = fakes(claims(("Waterfall is sequential.", ["water:0"])), verdict="BLOCK")
    assert Answerer(service, models).answer("waterfall")["response_type"] == "answer"
    assert models["guard"].seen == []


def test_a_failed_or_garbled_model_gives_excerpts(service):
    for models in (fakes("", fail=True), fakes("this is not JSON")):
        result = Answerer(service, models).answer("waterfall model")
        assert result["response_type"] == "excerpts" and result["answer"] is None
        assert result["passages"][0]["doc_id"] == "water" and result["detail"]


def test_without_a_key_the_api_returns_labelled_excerpts(service, settings):
    with TestClient(create_app(settings)) as client:
        body = client.post("/v1/answer", json={"query": "waterfall model"}).json()
    assert body["response_type"] == "excerpts" and body["answer"] is None and body["claims"] == []
    assert body["passages"][0]["chunk_id"] == "water:0" and "does not prove" in body["note"]


def test_agent_endpoint_returns_cited_claims_when_a_model_is_configured(service, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "_service", service)
    monkeypatch.setattr(agents, "_answerer", Answerer(service, fakes(claims(("Waterfall is sequential.", ["water:0"])))))
    monkeypatch.chdir(tmp_path)
    module = importlib.import_module("services.root_agent.api_agent")
    with TestClient(module.app) as client:
        result = client.post("/v1/agent/query", json={"session_id": "s", "user_id": "u", "text": "search waterfall"}).json()["result"]
    assert result["answer"] == "Waterfall is sequential. [water:0]" and result["response_type"] == "answer"
    assert result["search_results"][0]["document_id"] == "water"
