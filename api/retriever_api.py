# api/retriever_api.py
"""
FastAPI service for the EKIS retriever.

All retrieval lives in services/retrieval. Startup fails if the index does not
match storage/documents.json; build it with: python -m services.retrieval build
"""
from __future__ import annotations

import datetime
import json
import logging
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware

from services.retrieval.agents import Answerer
from services.retrieval.config import Settings
from services.retrieval.documents import load_documents, metadata_of
from services.retrieval.pipeline import SearchService

try:
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest
    SEARCH_COUNTER = Counter('ekis_search_requests_total', 'Total number of search requests')
except Exception:
    generate_latest = None

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("retriever_api")

API_KEY = os.getenv("RETRIEVER_API_KEY")


# ---------------------------
# Request and response types
# ---------------------------
class Document(BaseModel):
    id: str
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SearchResult(BaseModel):
    id: str
    score: float
    excerpt: Optional[str]
    metadata: Dict[str, Any]
    chunk_id: str
    rank: int
    scores: Dict[str, Optional[float]]


class QueryRequest(BaseModel):
    query: str
    top_k: int = Field(10, gt=0, le=100)
    filters: Optional[Dict[str, Any]] = None
    use_rerank: bool = True


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]
    took_ms: float
    query_steps: Dict[str, str]


class AnswerRequest(BaseModel):
    query: str
    top_k: Optional[int] = Field(None, gt=0, le=20, description="Passages given to the writer")
    filters: Optional[Dict[str, Any]] = None


class AnswerResponse(BaseModel):
    query: str
    response_type: str  # "answer", "not_found", "excerpts" or "refused"
    answer: Optional[str]
    claims: List[Dict[str, Any]]
    citations: List[Dict[str, Any]]
    rejected_citations: List[str]
    passages: List[Dict[str, Any]]
    detail: Optional[str]
    note: str
    query_steps: Dict[str, str]
    llm_model: Optional[str]
    took_ms: float


# ---------------------------
# API key middleware
# ---------------------------
class APIKeyMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, header_name: str = "authorization"):
        super().__init__(app)
        self.header_name = header_name

    async def dispatch(self, request: Request, call_next):
        if API_KEY is None:
            # no auth configured
            return await call_next(request)
        auth = request.headers.get("Authorization") or request.headers.get("authorization")
        if not auth or not auth.startswith("Bearer "):
            return JSONResponse(status_code=status.HTTP_401_UNAUTHORIZED, content={"detail": "Missing API key"})
        token = auth.split(" ", 1)[1]
        if token != API_KEY:
            return JSONResponse(status_code=status.HTTP_403_FORBIDDEN, content={"detail": "Invalid API key"})
        return await call_next(request)

# ---------------------------
# Helpers
# ---------------------------
def extract_text_from_pdf_file(pdf_path: Path) -> str:
    from pypdf import PdfReader
    try:
        reader = PdfReader(str(pdf_path))
        pages = []
        for p in reader.pages:
            t = p.extract_text()
            if t:
                pages.append(t)
        return "\n".join(pages).strip()
    except Exception:
        logger.exception("PDF extraction failed for %s", pdf_path)
        return ""

def make_backup(path: Path, data_dir: Path):
    try:
        if not path.exists():
            return None
        bdir = data_dir / "backups"
        bdir.mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        dest = bdir / f"{path.name}.backup.{ts}"
        shutil.copy2(path, dest)
        logger.info("Backed up %s -> %s", path, dest)
        return dest
    except Exception:
        logger.exception("Backup failed for %s", path)
        return None

def dump_debug(settings: Settings, payload: Dict[str, Any]) -> None:
    """Off unless EKIS_DEBUG_ENABLED is set."""
    if not settings.debug:
        return
    directory = settings.data_dir / "retriever_debug"
    directory.mkdir(parents=True, exist_ok=True)
    name = directory / f"search_{int(time.time() * 1000)}.json"
    name.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


async def save_upload(file: UploadFile, uploads_dir: Path) -> Path:
    uploads_dir.mkdir(parents=True, exist_ok=True)
    # Only the final name, so an uploaded filename cannot write outside uploads/.
    target = uploads_dir / Path(file.filename or "upload.pdf").name
    target.write_bytes(await file.read())
    return target


# ---------------------------
# App factory
# ---------------------------
def create_app(settings: Optional[Settings] = None) -> FastAPI:
    app = FastAPI(title="EKIS Retriever API", version="2.0")
    app.add_middleware(APIKeyMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[os.getenv("CORS_ORIGIN", "*")],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    settings = settings or Settings()
    service = SearchService(settings)
    answerer = Answerer(service)
    cache: Dict[tuple, tuple] = {}
    app.state.service = service
    app.state.answerer = answerer

    @app.on_event("startup")
    def startup_event():
        service.load()  # raises, and the server does not start, on any mismatch
        if settings.rerank:
            service.reranker  # load now, not on the first request
        logger.info("EKIS ready: %s", service.status())

    @app.get("/v1/health")
    def health():
        return {"status": "ok", "loaded_docs": service.status()["documents"]}

    if generate_latest is not None:
        @app.get("/metrics")
        def metrics():
            return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/search", response_model=SearchResponse)
    def search(req: QueryRequest):
        start = time.time()
        if generate_latest is not None:
            SEARCH_COUNTER.inc()
        service.refresh()
        key = (service.version, req.query, req.top_k, json.dumps(req.filters, sort_keys=True), req.use_rerank)
        if settings.cache and key in cache and start - cache[key][0] < settings.cache_ttl:
            return cache[key][1]

        found, steps = service.search_with_steps(req.query, req.top_k, req.filters, req.use_rerank)
        steps = {name: steps[name] for name in ("hyde", "rewrite")}
        results = [
            SearchResult(
                id=r.doc_id,
                score=r.score,
                excerpt=r.text[:300] + "..." if len(r.text) > 300 else r.text,
                metadata=r.metadata,
                chunk_id=r.chunk_id,
                rank=r.rank,
                scores=r.scores,
            )
            for r in found
        ]
        response = SearchResponse(query=req.query, results=results, took_ms=(time.time() - start) * 1000.0,
                                  query_steps=steps)
        dump_debug(settings, response.model_dump())
        if settings.cache and not any(s.startswith("failed") for s in steps.values()):
            cache[key] = (start, response)
        return response

    @app.post("/v1/answer", response_model=AnswerResponse)
    def answer(req: AnswerRequest):
        """
        An answer as claims that cite retrieved passages. Every cited ID is checked against
        what was retrieved; that does not prove the passage supports the claim. Without an
        LLM key, or if a call fails, response_type is "excerpts" and answer is null.
        With a key, the query and the passages are sent to Google.
        """
        start = time.time()
        result = answerer.answer(req.query, req.filters, req.top_k)
        return AnswerResponse(**result, took_ms=(time.time() - start) * 1000.0)

    @app.get("/v1/doc/{doc_id}", response_model=Document)
    def get_doc(doc_id: str):
        record = service.document(doc_id)
        if not record:
            raise HTTPException(status_code=404, detail="Document not found")
        return Document(id=record["id"], text=record.get("text", ""), metadata=metadata_of(record))

    @app.post("/v1/reindex")
    def reindex_sync():
        """
        Replace documents.json with the PDFs in uploads/ and rebuild the index.
        As in v1, documents that have no PDF in uploads/ are dropped; the old file is backed up.
        """
        pdf_files = sorted(settings.uploads_dir.glob("*.pdf"))
        if not pdf_files:
            return JSONResponse({"status": "no_pdfs_found", "pdfs_found": 0})
        records = []
        for pdf in pdf_files:
            text = extract_text_from_pdf_file(pdf)
            if not text:
                logger.warning("No selectable text extracted from %s; skipping.", pdf.name)
                continue
            records.append({"id": str(uuid.uuid4()), "text": text, "metadata": {"filename": pdf.name, "source": "uploads"}})
        if not records:
            return JSONResponse({"status": "no_readable_pdfs", "pdfs_found": len(pdf_files), "docs_ingested": 0})
        make_backup(settings.documents_path, settings.data_dir)
        service.replace_documents(records)
        return {"status": "success", "pdfs_found": len(pdf_files), "docs_ingested": len(records),
                "id_map_len": service.status()["vectors"]}

    @app.post("/v1/ingest")
    async def ingest_file(file: UploadFile = File(...)):
        """Upload one PDF, add it to documents.json and index it."""
        target = await save_upload(file, settings.uploads_dir)
        text = extract_text_from_pdf_file(target)
        if not text:
            raise HTTPException(status_code=400, detail="Uploaded PDF contains no selectable text (scanned/empty)")
        make_backup(settings.documents_path, settings.data_dir)
        doc_id = service.add_document(text, {"filename": target.name, "source": "ingest_upload"})
        return {"status": "uploaded_and_ingested", "doc_id": doc_id, "filename": target.name}

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.retriever_api:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("DEV_RELOAD", "false").lower() in ("1", "true"),
        workers=int(os.getenv("WORKERS", "1")),
    )
