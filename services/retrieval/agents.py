"""
The answer pipeline as a Google ADK Workflow (docs/DESIGN.md section 7):

    guard (LLM) -> check -> retrieve (plain function) -> writer (LLM) -> verify citations

Retrieval is a plain function on the user's original query, so no model can change
the query or the retrieved text. Without an LLM, or if a call fails, the caller gets excerpts.
"""
from __future__ import annotations

import asyncio
import logging
import threading

from . import answer
from .llm import new_client, thinking_config
from .pipeline import SearchService, get_service

logger = logging.getLogger(__name__)


class Answerer:
    def __init__(self, service: SearchService, models: dict | None = None):
        """`models` maps "guard" and "writer" to ADK model objects. Tests pass fakes."""
        self.service = service
        self.models = models

    @property
    def available(self) -> bool:
        return self.models is not None or self.service.llm.available

    def answer(self, query: str, filters: dict | None = None, top_k: int | None = None) -> dict:
        settings = self.service.settings
        state: dict = {"results": None, "refused": False, "claims": None, "steps": None}

        def retrieve_results():
            state["results"], state["steps"] = self.service.search_with_steps(
                query, top_k or settings.answer_chunks, filters)
            return state["results"]

        if not (query or "").strip():
            return answer.response(query, "not_found")
        if not self.available:
            return self._finish(answer.response(query, "excerpts", retrieve_results(),
                                                detail="no API key is set, or EKIS_LLM is off"), state)
        try:
            asyncio.run(asyncio.wait_for(self._run(query, state, retrieve_results), settings.llm_timeout * 4))
            if state["refused"]:
                return self._finish(answer.response(query, "refused"), state)
            if state["claims"] is None:
                raise RuntimeError("the writer returned nothing")
        except Exception as error:
            logger.warning("Answer generation failed: %s: %s", type(error).__name__, str(error)[:300])
            results = state["results"] if state["results"] is not None else retrieve_results()
            return self._finish(answer.response(query, "excerpts", results,
                                                detail=f"{type(error).__name__}: {str(error)[:200]}"), state)
        results = state["results"]
        kept, rejected = answer.check_citations(state["claims"], {r.chunk_id for r in results})
        if rejected:
            logger.warning("Rejected citation IDs that were not retrieved: %s", rejected)
        return self._finish(answer.response(query, "answer" if kept else "not_found", results, kept, rejected), state)

    def _finish(self, result: dict, state: dict) -> dict:
        steps = state["steps"] or {}
        result["query_steps"] = {name: steps.get(name, "off") for name in ("hyde", "rewrite")}
        result["llm_model"] = self.service.settings.llm_model if result["response_type"] in ("answer", "not_found") else None
        return result

    def _model(self, name: str, client):
        if self.models is not None:
            return self.models[name]
        from google.adk.models import Gemini

        return Gemini(model=self.service.settings.llm_model, client=client)

    async def _run(self, query: str, state: dict, retrieve_results) -> None:
        from google.adk import Event, Workflow
        from google.adk.agents import LlmAgent
        from google.adk.runners import InMemoryRunner
        from google.genai import types

        settings = self.service.settings
        # A new client per request: its connections belong to this event loop.
        client = None if self.models is not None else new_client(settings)

        def config(max_tokens):
            return types.GenerateContentConfig(temperature=0, max_output_tokens=max_tokens,
                                               thinking_config=thinking_config(settings.llm_model))

        def check(node_input):
            return Event(route="BLOCK" if str(node_input).strip().upper().startswith("BLOCK") else "OK")

        def refuse():
            state["refused"] = True
            return "refused"

        def retrieve():
            return answer.writer_input(query, retrieve_results())

        def verify(node_input):
            parse = answer.Claims.model_validate_json if isinstance(node_input, str) else answer.Claims.model_validate
            state["claims"] = parse(node_input).claims
            return "checked"

        writer = LlmAgent(name="writer", model=self._model("writer", client), instruction=answer.WRITER_INSTRUCTION,
                          output_schema=answer.Claims, generate_content_config=config(1500))
        tail = [(retrieve, writer), (writer, verify)]
        if settings.guard:
            guard = LlmAgent(name="guard", model=self._model("guard", client), instruction=answer.GUARD_INSTRUCTION,
                             generate_content_config=config(20))
            edges = [("START", guard, check), (check, {"BLOCK": refuse, "OK": retrieve}), *tail]
        else:
            edges = [("START", retrieve), *tail]

        runner = InMemoryRunner(node=Workflow(name="ekis", edges=edges))
        await runner.session_service.create_session(app_name=runner.app_name, user_id="ekis", session_id="one")
        message = types.Content(role="user", parts=[types.Part(text=query)])
        async for event in runner.run_async(user_id="ekis", session_id="one", new_message=message):
            if event.error_code:
                raise RuntimeError(f"{event.error_code}: {event.error_message}")


_answerer: Answerer | None = None
_lock = threading.Lock()


def get_answerer() -> Answerer:
    global _answerer
    with _lock:
        service = get_service()
        if _answerer is None or _answerer.service is not service:
            _answerer = Answerer(service)
        return _answerer
