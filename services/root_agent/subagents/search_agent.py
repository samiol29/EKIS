# services/root_agent/subagents/search_agent.py
import os
from typing import List, Dict, Any, Optional
import logging

# Shared search pipeline and document store
from services.retrieval.pipeline import get_service
from services.storage.document_store import DocumentStore

# HTTP client: prefer requests (stable). If not present, try httpx.
try:
    import requests
    HTTP_CLIENT = "requests"
except Exception:
    try:
        import httpx
        HTTP_CLIENT = "httpx"
    except Exception:
        HTTP_CLIENT = None

logger = logging.getLogger("root_agent.search_agent")


class SearchAgent:
    """
    Semantic search agent.
    Priority:
      1) Call local retriever HTTP API (if enabled)
      2) Fallback: run the same pipeline in this process
    """
    def __init__(self, api_url: str = "http://127.0.0.1:8000/v1/search"):
        self.api_url = os.getenv("RETRIEVER_API_URL", api_url)
        # By default prefer the retriever API; controlled by env var USE_RETRIEVER_API
        self.use_api = os.getenv("USE_RETRIEVER_API", "true").lower() in ("1", "true", "yes")
        self.store = DocumentStore()

    def _map_api_result(self, r: Dict[str, Any]) -> Dict[str, Any]:
        """
        Map retriever API result -> unified result shape:
        { document_id, filename, score, excerpt }
        """
        doc_id = r.get("id") or r.get("document_id") or r.get("doc_id")
        score = r.get("score")
        excerpt = r.get("excerpt") or ""
        metadata = r.get("metadata") or {}
        filename = metadata.get("filename") or metadata.get("source") or metadata.get("title") or None

        # If excerpt missing, try to fetch from local DocumentStore as a fallback
        if not excerpt and doc_id:
            try:
                doc = self.store.get_document(doc_id)
                if doc:
                    excerpt = (doc.get("text") or "")[:500]
            except Exception:
                logger.debug("DocumentStore lookup failed for doc_id=%s", doc_id, exc_info=True)

        return {
            "document_id": doc_id,
            "chunk_id": r.get("chunk_id"),
            "filename": filename,
            "score": score,
            "excerpt": excerpt
        }

    def _derive_base_url(self) -> str:
        """
        Derive base URL for document GET calls from configured self.api_url,
        avoiding accidental doubling like '/v1/v1/doc/...'.
        Examples:
          - http://127.0.0.1:8000/v1/search  -> http://127.0.0.1:8000/v1
          - http://127.0.0.1:8000/search     -> http://127.0.0.1:8000
          - http://127.0.0.1:8000/v1/        -> http://127.0.0.1:8000/v1
        """
        url = self.api_url.rstrip("/")
        if url.endswith("/search"):
            return url[: -len("/search")]
        # if last segment looks like 'v1' or similar, keep it as-is
        return url

    def answer_query(self, query: str, k: int = 5) -> Dict[str, Any]:
        """
        Synchronous method used by router. Returns dict:
        { "query": ..., "results": [ {document_id, filename, score, excerpt}, ... ] }
        This version ensures excerpts are populated by fetching /v1/doc/{doc_id}
        from the retriever API when missing.
        """
        enriched = []

        # 1) Try HTTP API if enabled & HTTP client available
        if self.use_api and HTTP_CLIENT is not None:
            try:
                logger.debug("SearchAgent calling retriever API %s (client=%s)", self.api_url, HTTP_CLIENT)
                payload = {"query": query, "top_k": k, "use_rerank": True}
                if HTTP_CLIENT == "requests":
                    resp = requests.post(self.api_url, json=payload, timeout=15)
                    resp.raise_for_status()
                    j = resp.json()
                else:
                    import httpx as _httpx
                    with _httpx.Client(timeout=15.0) as client:
                        r = client.post(self.api_url, json=payload)
                        r.raise_for_status()
                        j = r.json()

                results = j.get("results", [])
                enriched = [self._map_api_result(r) for r in results]

                # Attempt to populate missing excerpts via GET /v1/doc/{id}
                base_url = self._derive_base_url()
                for r in enriched:
                    if (not r.get("excerpt")) and r.get("document_id"):
                        doc_id = r["document_id"]
                        try:
                            doc_json = None
                            doc_url = f"{base_url}/doc/{doc_id}"
                            if HTTP_CLIENT == "requests":
                                doc_resp = requests.get(doc_url, timeout=8)
                                if doc_resp.status_code == 200:
                                    doc_json = doc_resp.json()
                            else:
                                import httpx as _httpx
                                with _httpx.Client(timeout=8.0) as client:
                                    dr = client.get(doc_url)
                                    if dr.status_code == 200:
                                        doc_json = dr.json()

                            if doc_json:
                                txt = doc_json.get("text") or ""
                                meta = doc_json.get("metadata") or {}
                                r["excerpt"] = txt[:500] if txt else r.get("excerpt") or ""
                                r["filename"] = meta.get("filename") or meta.get("title") or r.get("filename")
                        except Exception:
                            logger.debug("Failed to fetch doc %s from retriever API (%s)", doc_id, doc_url, exc_info=True)
                            # ignore and fallback below

                # Fallback to local DocumentStore for any still-missing excerpts
                for r in enriched:
                    if (not r.get("excerpt")) and r.get("document_id"):
                        try:
                            doc = self.store.get_document(r["document_id"])
                            if doc:
                                r["excerpt"] = (doc.get("text") or "")[:500]
                                r["filename"] = r.get("filename") or doc.get("filename") or doc.get("id")
                        except Exception:
                            logger.debug("DocumentStore fallback failed for %s", r.get("document_id"), exc_info=True)

                return {"query": query, "results": enriched}

            except Exception as e:
                logger.exception("retriever API failed (%s). Falling back to local FAISSIndex.", e)

        # 2) Fallback: the same pipeline, in this process
        try:
            enriched = [
                {"document_id": r.doc_id, "chunk_id": r.chunk_id, "filename": r.metadata.get("filename"),
                 "score": r.score, "excerpt": r.text[:500]}
                for r in get_service().search(query, top_k=k)
            ]
            return {"query": query, "results": enriched}
        except Exception as e:
            logger.exception("Local search failed: %s", e)
            return {"query": query, "results": []}
