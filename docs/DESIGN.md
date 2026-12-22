# EKIS v2 design

Status: proposal. No v2 code has been written. The original code is tagged `v1-original`.

## 1. Goal

One local retrieval system: chunking, vector search, BM25, HyDE, rank fusion, re-ranking and cited answers. Every README claim is true when the build ends.

## 2. What v1 does today

Verified by running the API on a copy of the committed files:

- A search returns results with empty text. The default index (`./faiss.index`, `./id_map.json`) holds 3 vectors whose IDs are not in `storage/documents.json`.
- `DocumentStore` has no `get_document` or `all_documents`, because both are indented outside the class.
- `all-mpnet-base-v2` reads at most 384 tokens. The stored documents are 79 to 55,308 tokens long. For the two largest, 0.7% of the text is embedded.

### Agents and citations

| | Local API | Kaggle notebook only |
|---|---|---|
| Google ADK pipeline | No. `services/root_agent/router.py` routes by keyword rules (`nlu.py`) | Yes. Cell 10: `GuardrailAgent` (line 5), `RetrieverAgent` (line 21), `WriterAgent` (line 38), `SequentialAgent` (line 65) |
| Cited answers | No. `writer_agent.py:14-37` joins excerpts and cites nothing | Partly. Cell 6 line 47 tags chunks `[Source: file.pdf]`; cell 10 line 59 asks the writer to keep the tags |

The notebook's citations name a file, not a chunk, and no code checks them. Both features are therefore in the v2 plan.

## 3. Data flow

```mermaid
flowchart TD
    subgraph Indexing
        D[documents.json] --> C[Chunker] --> E[mpnet embeddings] --> F[(FAISS)]
        C --> B[(BM25)]
        F --- M[manifest.json]
        B --- M
    end
    subgraph Search
        Q[Query] --> R{Rewrite on?}
        R --> QV[Query vector]
        Q --> H{HyDE on?} --> P[Hypothetical passages] --> QV
        QV --> VS[Vector search]
        Q --> KS[BM25 search]
        VS --> RRF[Reciprocal rank fusion]
        KS --> RRF
        RRF --> CE[Cross-encoder re-rank] --> OUT[Ranked chunks, one best per document]
    end
    subgraph Answer
        OUT --> W[Writer LLM] --> V[Citation check] --> A[Answer or 'not found in the documents']
    end
    F --> VS
    B --> KS
```

## 4. Modules

New package `services/retrieval/`. Existing modules stay and call into it.

| Module | Job |
|---|---|
| `config.py` | All settings, read once from the environment |
| `chunking.py` | Split documents into chunks |
| `embeddings.py` | Wrap the existing `FAISSIndex` model; batch and normalise |
| `bm25.py` | Build and query the BM25 index |
| `index.py` | Build, save, load and verify both indexes and the manifest |
| `hyde.py`, `rewrite.py` | Query-side LLM steps |
| `llm.py` | One client with timeout, cache and call counting |
| `fusion.py` | Reciprocal rank fusion |
| `rerank.py` | Cross-encoder over full chunks |
| `pipeline.py` | Run the enabled steps and record each score |
| `answer.py` | Write an answer and check its citations |
| `agents.py` | ADK pipeline |

`api/retriever_api.py`, `services/storage/retriever.py` and `search_agent.py` all call `pipeline.py`, so there is one search path instead of three.

## 5. Settings

| Variable | Default | Meaning |
|---|---|---|
| `EKIS_VECTOR` | on | Vector search |
| `EKIS_BM25` | on | BM25 search |
| `EKIS_RERANK` | on | Cross-encoder re-ranking |
| `EKIS_HYDE` | off | Needs an LLM |
| `EKIS_REWRITE` | off | The old query rewriting |
| `EKIS_HYDE_PASSAGES` | 1 | Passages per query |
| `EKIS_LLM_MODEL` | chosen in Stage 5 | Model for HyDE, rewriting and answers |
| `EKIS_LLM_TIMEOUT_S` | 10 | After this, HyDE falls back to plain vector search |
| `EKIS_CANDIDATE_POOL` | 100 | Chunks taken from each search, independent of `top_k` |
| `EKIS_RERANK_DEPTH` | 50 | Fused candidates that are re-ranked |
| `EKIS_RRF_K` | 60 | Fusion constant |
| `EKIS_CHUNK_MAX_TOKENS` | 320 | Includes the title prefix; the model limit is 384 |
| `EKIS_CHUNK_OVERLAP_TOKENS` | 50 | Whole sentences repeated between neighbouring chunks |
| `EKIS_CACHE` | off | Result cache |
| `EKIS_DEBUG_ENABLED` | off (v1: on) | Debug files |

The numeric defaults are starting values, not tuned results. Any tuning must use development data, never test queries.

## 6. Design choices

| Choice | Why | Main alternative | Why not |
|---|---|---|---|
| Keep `all-mpnet-base-v2` | Free, local, repeatable, already in EKIS | A newer or hosted embedding model | It would mix a model upgrade into the v1 to v2 comparison |
| Split on structure, then on embedding-similarity drops, under a token cap | Keeps related sentences together and never truncates | Fixed-size windows | Simpler and a strong baseline, but cuts mid-topic. Semantic splitting is not guaranteed to score better |
| `bm25s` with a Snowball stemmer and English stopwords | Real BM25 with configurable `k1` and `b`, pure Python install | Pyserini (Lucene) | Needs Java. It is closer to published BEIR baselines |
| Keep FAISS `IndexFlatIP` | Exact search, fast at this size | Approximate index (HNSW) | Adds error and settings without a need |
| Reciprocal rank fusion, k=60 | Uses ranks, so BM25 and cosine scales need no calibration | Weighted score sum | Needs a weight tuned on labelled data |
| Keep the `ms-marco-MiniLM-L-6-v2` cross-encoder | Already in v1 | A larger re-ranker | Slower, and another changed variable |
| HyDE averages the query and passage embeddings | Follows Gao et al. (2022); the query limits drift from a wrong passage | Passage embedding only | More exposed to hallucination |
| HyDE off by default | Default search stays local and free | On by default | Every search would need a key, cost money and leave the machine |
| Retrieval is a plain function in the agent pipeline | An LLM cannot alter the query or the retrieved text | v1 notebook: an LLM agent calls a tool | Its instruction to pass text through unchanged cannot be enforced |
| ADK `Workflow` | `SequentialAgent` is deprecated in the installed ADK 2.17.1 | `SequentialAgent` | Scheduled for removal |
| Code checks every citation | A cited chunk ID must be one that was retrieved | Trust the prompt | Invented citations would pass |

The citation check proves that a cited chunk exists and was retrieved. It does not prove that the chunk supports the claim.

## 7. Details that affect correctness

- **Index safety.** The manifest stores each document's ID and content hash, the embedding model and the chunk settings. The API refuses to start on any mismatch and prints the rebuild command.
- **Adding and removing.** Changed documents are re-chunked, both indexes are rebuilt from the stored chunks, and the files are swapped in together. `bm25s` has no incremental update.
- **Stable order.** Ties are broken by chunk ID.
- **Short result lists.** Results are one best chunk per document, so a `top_k` above the number of matching documents returns fewer.
- **Headings.** The stored text comes from PDF extraction and has lost font information, so heading detection is a heuristic. Stage 3 shows examples.
- **Rewriting and HyDE.** Rewriting changes only the vector-search query, as in the notebook. BM25 and the re-ranker always use the original query.

## 8. API compatibility

Kept: `/v1/health`, `/metrics`, `/v1/search`, `/v1/doc/{id}`, `/v1/reindex`, `/v1/ingest`, `/v1/agent/query`, `/query`, `/upload_file`, `/index_status`, `/health`.

Changes that need approval:

1. `/v1/search` keeps its fields but `score` becomes the final pipeline score. It adds `chunk_id` and a score per step.
2. New endpoint `POST /v1/answer` for cited answers.
3. `writer_agent` answers change from joined excerpts to cited claims, with the excerpt behaviour kept when no LLM key is set.

## 9. Build order

| Stage | Delivers | Paid calls |
|---|---|---|
| 2 | Store methods, index check, fixed candidate pool, optional cache and debug, tests | No |
| 3 | Chunker and rebuilt index | No |
| 4 | BM25, kept in sync with vectors | No |
| 5 | HyDE, rewriting, LLM cache and fallback | Yes, after approval |
| 6 | Fusion, re-ranking, answers, ADK pipeline | Yes, after approval |
| 7 | Switches, tests, README | No |
| 8 | `eval/PLAN.md` | No |

`storage/` and the index files are backed up before Stage 2 changes anything.

## 10. Environment

macOS on Apple M5, 16 GB. Python 3.12 in `.venv`.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock.txt
source .venv/bin/activate
```

Direct dependencies are in `requirements.txt`; every installed version is in `requirements.lock.txt`. The two local models download from Hugging Face on first use.

Suggested, not done:

- Delete the local `venv/` folder (402 MB, built for Windows). It was never committed, and `.gitignore` already lists it.
- Stop tracking the generated files under `storage/` (debug dumps, backups, `memory.json`). They would remain in Git history.
- Remove the one-off repair scripts in the repo root once Stage 3 replaces them.
- Add `.gitattributes` to settle the line-ending differences in the working tree.

`.env` sets `GEMINI_MODEL=gemini-2.5-flash`, which was [deprecated on December 1, 2026](https://ai.google.dev/gemini-api/docs/deprecations). Stage 5 chooses the model.

## 11. README claims

"Notebook" means true of the 2025 notebook, which can no longer run.

| # | Claim | Now | Verdict |
|---|---|---|---|
| 1 | Badges: Python 3.10+, ADK 0.4.0 | Unverified; 2.17.1 is installed | Replace with tested versions |
| 2 | Employees spend 20% of the workweek searching | No source | Remove |
| 3 | Two standalone architectures | Yes (API and notebook) | Remove; v2 is one system |
| 4 | Local, privacy-first vector search with no LLM | Yes, apart from model downloads | True after v2 only for the default search; HyDE and answers send text to Google |
| 5 | Deterministic | Vector search is | True after v2 with LLM steps off |
| 6 | Uses `all-MiniLM-L6-v2` | No, `mpnet` | Remove |
| 7 | Custom PyPDF ingestion | Yes (also `pdfplumber` in one path) | True after v2 |
| 8 | Chunks on semantic boundaries | No | True after v2 |
| 9 | Endpoint `/v1/retriever/search` | No, it is `/v1/search` | Remove |
| 10 | Sub-millisecond retrieval | No measurement | Remove; report measured times |
| 11 | Air-gapped | Not on first run | True after v2 for default search once models are cached; test it |
| 12 | System B: ADK, Gemini 2.5 Flash, Kaggle | Notebook, which uses Flash-Lite | Remove; describe v2 |
| 13 | Guardrail, Retriever, Writer pipeline | Notebook | True after v2 |
| 14 | Long-term session state, multi-step queries | No. The API stores messages in a JSON file; the notebook starts a new session per query | Remove |
| 15 | FAISS semantic search | Yes | True now |
| 16 | BM25 keyword search | No. Notebook counts substring matches | True after v2 |
| 17 | HyDE | No. Notebook rewrites the query | True after v2 |
| 18 | Guardrail blocks before compute is wasted | Notebook; it is itself an LLM call | Reword after v2: blocks before retrieval |
| 19 | Retriever outputs raw text, nothing lost | Prompt only | True after v2 (plain function), reworded |
| 20 | Writer shows chain of thought, "audit-ready" | Notebook prompt | Remove; replace with checked citations |
| 21 | Lazy loading for Cloud Run and Vertex AI | No such code found | Remove |
| 22 | PCA shows policy left, technical right, "proving" the hybrid brain | No. The separate right-hand cluster is the Google Cloud whitepaper; PCA of embeddings tests nothing about hybrid search. The image link is also broken | Remove |
| 23 | ADK Evaluator ran a golden test suite, all passed | No. A custom keyword check ran; one case was "PASS (Weak)" with its keyword missing | Remove |
| 24 | `cd system-1`, `uvicorn main:app` | No such folder or file | Replace with working steps |
| 25 | Notebook quick start and Gradio chat | No, the embedding model is retired | Remove; covered by the notebook note |
| 26 | Recaptures lost productivity; "full day of innovation" | Unsupported | Remove |

"Enterprise-grade" and "production ready" wording should also go.
