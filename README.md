# EKIS: Enterprise Knowledge Intelligence System

A local search system over your own documents: chunking, vector search, BM25, rank fusion, cross-encoder re-ranking, optional HyDE, and answers that cite the passages they were built from. A 2025 capstone project, rebuilt in 2026.

> **The Kaggle notebook** (`notebooks/ekis-google-capstone.ipynb`) is the original 2025 capstone version and is kept unchanged. Its embedding model, `text-embedding-004`, [was shut down on January 14, 2026](https://ai.google.dev/gemini-api/docs/deprecations), so it no longer runs as written. The original code is tagged `v1-original`.

**Search quality has not been measured.** The tests show that the parts behave as described. They do not show that results are good, or better than v1.

## How it works

```mermaid
flowchart TD
    D[documents.json] --> C[Chunker] --> F[(FAISS: mpnet vectors)]
    C --> B[(BM25)]
    Q[Query] --> H{HyDE on?} -->|passage moves the query vector| F
    Q --> F
    Q --> B
    F --> R[Reciprocal rank fusion]
    B --> R
    R --> X[Cross-encoder re-rank] --> S[Ranked chunks]
    S --> W[Writer LLM] --> V[Citation ID check] --> A[Answer, or 'not found in the documents']
```

- **Chunking:** `semantic` (headings, paragraphs, sentences, and drops in embedding similarity) or `fixed` windows. No chunk is longer than the embedding model can read.
- **Search:** FAISS exact search with `all-mpnet-base-v2`, and BM25 (`bm25s`, Lucene variant, stemmed) over the same chunks, merged by reciprocal rank fusion (k=60).
- **Re-ranking:** `ms-marco-MiniLM-L-6-v2` scores the query against each full chunk of the top 50.
- **HyDE** (off by default): an LLM writes a passage that could answer the query, and vector search uses the mean of the two embeddings. BM25 and the re-ranker only ever see your query.
- **Answers:** a Google ADK `Workflow` runs a guard check, the search, a writer and a citation check. A cited ID that was not retrieved for the request is removed, and a claim with no citation left is dropped. **This does not prove that a cited passage supports the claim.**
- **Index safety:** the server refuses to start if the index does not match `documents.json` or the settings.

## Quick start

Python 3.12. Tested on macOS (Apple M5) only. The two local models download from Hugging Face on first use (about 1 GB on disk).

```bash
git clone https://github.com/samiol29/ekis-capstone.git
cd ekis-capstone
git checkout ekis-v2
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt
python -m services.retrieval build
uvicorn api.retriever_api:app --port 8000
```

API docs: http://localhost:8000/docs

```bash
curl -s localhost:8000/v1/search -H 'content-type: application/json' \
     -d '{"query": "data residency in Europe", "top_k": 3}'
```

From the command line:

```bash
python -m services.retrieval search "multi-head attention"            # fused and re-ranked
python -m services.retrieval search "multi-head attention" --method bm25
python -m services.retrieval search "multi-head attention" --hyde     # needs a key
python -m services.retrieval answer "Why use multi-head attention?"   # needs a key
python -m pytest                                                      # no key, no paid calls
```

## Adding a Gemini key (HyDE, rewriting, answers)

Search needs no key. Put one of these lines in a file called `.env` in the project root (it is in `.gitignore`), or set it in your shell:

```
GOOGLE_API_KEY=your-key
```

`GEMINI_API_KEY` works too. Create a key at [Google AI Studio](https://aistudio.google.com/apikey). Only the key is read from `.env`; other settings come from shell variables.

The default model is `gemini-3.5-flash-lite`, which [has a free tier](https://ai.google.dev/gemini-api/docs/pricing) (checked December 2026). Whether your calls are free depends on your Google project having no billing set up; EKIS cannot check this.

**What leaves your machine when a key is set:** HyDE and rewriting send your query; `/v1/answer` and the agent endpoints send your query and passages from your documents. On the free tier Google may use this to improve its products. Set `EKIS_LLM=off` to send nothing.

Without a key, or if a call fails or takes longer than 10 s, search uses the plain query and answers return excerpts labelled as such.

## Endpoints

`uvicorn api.retriever_api:app`

| Endpoint | Does |
|---|---|
| `POST /v1/search` | Ranked chunks with the BM25, vector, fusion and re-rank scores. Order by `rank` |
| `POST /v1/answer` | `response_type` is `answer`, `not_found`, `excerpts` or `refused` |
| `POST /v1/ingest` | Add one PDF with selectable text |
| `POST /v1/reindex` | **Replaces** the documents with the PDFs in `uploads/` (backs up the old file first) |
| `GET /v1/doc/{id}`, `/v1/health`, `/metrics` | Document text, status, request counter |

Set `RETRIEVER_API_KEY` to require a bearer token on this API.

The agent API from v1 is also kept: `uvicorn services.root_agent.api_agent:app` (`POST /v1/agent/query`) or `services.root_agent.api:app` (`/query`, `/upload_file`, `/index_status`). It picks an intent by keyword rules and has no authentication.

## Settings

Shell variables. Values that change chunking or BM25 need `python -m services.retrieval build`.

| Variable | Default | Meaning |
|---|---|---|
| `EKIS_VECTOR`, `EKIS_BM25` | on | The two searches. At least one must be on |
| `EKIS_RERANK` | on | Cross-encoder re-ranking |
| `EKIS_HYDE`, `EKIS_REWRITE` | off | LLM steps on the vector query |
| `EKIS_HYDE_PASSAGES` / `_TEMPERATURE` | 1 / 0 | More than one passage needs temperature above 0 |
| `EKIS_LLM` | on | `off` never calls an LLM, even with a key |
| `EKIS_LLM_MODEL` | gemini-3.5-flash-lite | |
| `EKIS_LLM_TIMEOUT_S` | 10 | Deadline for HyDE and rewrite calls |
| `EKIS_LLM_CACHE` | on | Keeps HyDE and rewrite replies in `storage/llm_cache/` |
| `EKIS_GUARD` | on | Safety check before an answer |
| `EKIS_ANSWER_CHUNKS` | 5 | Passages given to the writer |
| `EKIS_CHUNKER` | semantic | or `fixed` |
| `EKIS_CHUNK_MAX_TOKENS` / `_OVERLAP_TOKENS` / `_MIN_TOKENS` | 320 / 50 / 80 | |
| `EKIS_CHUNK_BREAKPOINT_PERCENTILE` / `_WINDOW` | 10 / 3 | Where semantic mode cuts |
| `EKIS_CANDIDATE_POOL` / `EKIS_RERANK_DEPTH` | 100 / 50 | |
| `EKIS_RRF_K` | 60 | Fusion constant |
| `EKIS_MAX_CHUNKS_PER_DOC` | 3 | Per result list |
| `EKIS_BM25_K1` / `EKIS_BM25_B` | 1.2 / 0.75 | Standard values, not tuned |
| `EKIS_CACHE`, `EKIS_DEBUG_ENABLED` | off | Result cache, debug files |

Numeric defaults are starting values, not tuned results.

## Measured on the six included documents (656 chunks, Apple M5)

Median time per search over 30 queries, models already loaded:

| Setup | Median |
|---|---|
| Vector and BM25, fused and re-ranked (default) | 163 ms |
| Vector and BM25, fused, no re-ranking | 5 ms |
| LLM steps | adds network time: 1.6 to 6 s seen, and some calls passed the 10 s deadline |

## What has been run against the real model, and what has not

Run by hand with `gemini-3.5-flash-lite` in December 2026: HyDE, query rewriting, cited answers (three, checked by hand against their passages), "not found" for an unrelated question, and one refused harmful request.

**UNTESTED with a real model:** HyDE with more than one passage; the removal of an invented citation (no real reply has contained one; it is tested with a fake model); how often the guard is wrong in either direction.

The automated tests use fake models for every LLM step.

## Limitations

- Search quality and answer accuracy are not measured.
- A search can return fewer than `top_k` results: at most 3 chunks come from one document, and this collection is small. 4 of 10 sample queries returned fewer than 10.
- Heading detection is a guess from plain text. Some footnotes are read as headings and show up as section names.
- Scanned PDFs are not supported (no OCR).
- Built for one machine and a small collection. Concurrent writers in separate processes, large collections, Windows, Linux and `.docx` upload are untested.
- Older one-off scripts in the repository root and `scripts/` are from v1. They do not use the current index.

## Layout

| Path | Contents |
|---|---|
| `services/retrieval/` | Chunking, indexes, search, HyDE, fusion, re-ranking, answers |
| `api/retriever_api.py` | Retriever API |
| `services/root_agent/` | Agent API |
| `tests/` | `python -m pytest` |
| `docs/DESIGN.md` | Design choices and alternatives |
