# EKIS v2 design

Status: built on branch `ekis-v2` (stages 2 to 7). Search quality is not measured. The original code is tagged `v1-original`. Sections 2 and 12 describe v1 as it was.

## 1. Goal

One local retrieval system: chunking, vector search, BM25, HyDE, rank fusion, re-ranking and cited answers. Every README claim is true when the build ends.

## 2. What v1 does today

Verified by running the API on a copy of the committed files:

- A search returns results with empty text. The default index (`./faiss.index`, `./id_map.json`) holds 3 vectors whose IDs are not in `storage/documents.json`.
- `DocumentStore` has no `get_document` or `all_documents`, because both are indented outside the class.
- `all-mpnet-base-v2` reads at most 384 tokens. The stored documents are 79 to 55,308 tokens long. For the two largest, 0.7% of the text is embedded.
- The 3 indexed vectors are three identical `mpnet` embeddings of `sample_test_document.pdf`, committed on 28 Nov 2025 (`f258b8d`). On 29 Nov (`6ed9a83`) the document store moved to `storage/`, but the index default stayed in the repo root.

### Agents and citations

| | Local API | Kaggle notebook only |
|---|---|---|
| Google ADK pipeline | No. `services/root_agent/router.py` routes by keyword rules (`nlu.py`) | Yes. Cell 10: `GuardrailAgent` (line 5), `RetrieverAgent` (line 21), `WriterAgent` (line 38), `SequentialAgent` (line 65) |
| Cited answers | No. `writer_agent.py:14-37` joins excerpts and cites nothing | Partly. Cell 6 line 47 tags chunks `[Source: file.pdf]`; cell 10 line 59 asks the writer to keep the tags |

The notebook's citations name a file, not a chunk, and no code checks them. Both features are therefore in the v2 plan. The classes in `services/root_agent/subagents/` are plain Python, not ADK sub-agents.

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
        RRF --> CE[Cross-encoder re-rank] --> OUT[Ranked chunks, at most N per document]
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
| `embeddings.py` | Load the same model as the old `FAISSIndex` class, without its index files; batch and normalise |
| `bm25.py` | Build and query the BM25 index |
| `index.py` | Build, save, load and verify the indexes and the manifest. BM25 is rebuilt from the saved chunks on load, so it has no file of its own |
| `hyde.py`, `rewrite.py` | Query-side LLM steps |
| `llm.py` | One client with timeout, cache and call counting |
| `fusion.py` | Reciprocal rank fusion |
| `rerank.py` | Cross-encoder over full chunks |
| `pipeline.py` | Run the enabled steps and record each score |
| `answer.py` | Write an answer and check its citations |
| `agents.py` | ADK pipeline |

`api/retriever_api.py`, `services/storage/retriever.py` and `search_agent.py` all call `pipeline.py`, so there is one search path instead of three.

## 5. Components

### 5.1 Chunking

- **Modes.** `EKIS_CHUNKER=semantic` (default) or `fixed`.
  - `semantic`: split at headings, then paragraphs, then sentences. Start a new chunk where the embedding similarity between the 3 sentences before a gap and the 3 after it drops sharply (lowest 10% in that document). Comparing single sentences was tried and found the wrong boundary.
  - `fixed`: windows of a set token length with overlap, ignoring structure. It is the baseline.
- **Measurement.** Both modes count tokens with the embedding model's own tokenizer, on the exact string that will be embedded (title prefix, text and special tokens). Token counts of pieces are not added together.
- **Limits.** Target 320 tokens, overlap 50. The hard limit is read from the model (`max_seq_length`, 384 today), and a setting above it is rejected. A sentence longer than the limit is split by tokens.
- **Guarantee.** The index build raises an error on an oversized chunk. A test tokenizes every chunk without truncation and fails if any exceeds the limit, using the stored documents plus awkward inputs (a huge sentence, a long string without spaces, a table).
- **Stored per chunk.** Chunk ID (`<doc_id>:<position>`), document ID, title, section heading, position and character offsets.
- **Limitation.** The stored PDF text has lost font information, so heading detection is a heuristic.

### 5.2 HyDE and query rewriting

- The LLM writes `EKIS_HYDE_PASSAGES` short passages (default 1) that could answer the query.
- Query vector = normalised mean of the query embedding and the passage embeddings (Gao et al., 2022).
- **The passages are used for vector search only.** BM25 and the re-ranker receive the user's original query. A test checks this.
- Output length is capped so that a passage fits the embedding limit; its token count is logged.
- The cache key covers the model, prompt, settings and query.
- On a timeout or error, search falls back to the plain query vector and logs it.
- Rewriting is a separate switch and is not called HyDE. It changes only the text embedded for vector search, as in the notebook.

### 5.3 Fusion

- Reciprocal rank fusion over chunk ranks: `score = sum(1 / (60 + rank))` across the searches that returned the chunk.
- Each search contributes `EKIS_CANDIDATE_POOL` chunks (100), whatever `top_k` is.
- With one search switched off, the order is that of the other.
- Ties are broken by chunk ID.

### 5.4 Re-ranking

- `ms-marco-MiniLM-L-6-v2` scores the original query against the full text of each of the top `EKIS_RERANK_DEPTH` fused chunks (50).
- Its limit is 512 tokens for query and chunk together. If a long query would overflow it, the query is shortened and logged; the chunk is never cut.
- Results then keep at most `EKIS_MAX_CHUNKS_PER_DOC` chunks per document (default 3). Chunks below the re-rank depth follow in fused order. A document-level score, as the experiment needs, is its best chunk's score.
- Each result carries `rank` and the BM25, vector, fusion and re-rank scores. `score` is the re-rank score, or the fusion score for results that were not re-ranked, so order by `rank`.

### 5.5 Answers and citations

- The writer receives the retrieved chunks with their IDs and returns a list of claims, each with chunk IDs.
- `/v1/answer` **rejects every citation ID that was not retrieved for that request** and lists it in `rejected_citations`. A claim left without a valid citation is dropped. If no claim is left, the response says "not found in the documents".
- **This does not prove that a cited chunk supports the claim.** It proves only that the chunk exists and was retrieved. The README and the API description must say so.
- **Without an LLM key, or if the call fails,** the response has `response_type: "excerpts"` and `answer: null`, and lists passages. Excerpts are never presented as an answer. Agent endpoints keep their `answer` field for compatibility, but its text starts with "Excerpts only, no answer was generated".

### 5.6 Index safety

The manifest stores:

- the embedding model name, its token limit and dimension
- the chunker mode and settings, and the BM25 settings
- the ordered chunk IDs (position in the list is the FAISS row)
- a SHA-256 hash of every document

Loading fails, and the API does not start, if any of these disagrees with the configuration or with `documents.json`, or if the chunk, vector and BM25 counts differ. The error names the mismatch and the rebuild command. v1's silent fallback to hash-based dummy vectors is removed. `/v1/ingest` and `/v1/reindex` update the manifest with the index.

Changed documents are re-chunked, both indexes are rebuilt from the stored chunks, and the files are swapped in together. `bm25s` has no incremental update.

## 6. Settings

| Variable | Default | Meaning |
|---|---|---|
| `EKIS_VECTOR` | on | Vector search |
| `EKIS_BM25` | on | BM25 search |
| `EKIS_RERANK` | on | Cross-encoder re-ranking |
| `EKIS_HYDE` | off | Needs an LLM |
| `EKIS_REWRITE` | off | The old query rewriting |
| `EKIS_GUARD` | on | Safety check before retrieval, only when an LLM is configured |
| `EKIS_HYDE_PASSAGES` | 1 | Passages per query |
| `EKIS_HYDE_TEMPERATURE` | 0 | Must be above 0 for more than one passage |
| `EKIS_LLM` | on | `off` never calls an LLM, even with a key |
| `EKIS_LLM_MODEL` | `gemini-3.5-flash-lite` | Model for HyDE, rewriting and answers. Has a free tier and no announced shutdown date (December 2026) |
| `EKIS_LLM_TIMEOUT_S` | 10 | Then fall back. Answers allow four times this for the whole pipeline |
| `EKIS_LLM_CACHE` | on | HyDE and rewrite replies, on disk |
| `EKIS_ANSWER_CHUNKS` | 5 | Passages given to the writer |
| `EKIS_CHUNKER` | semantic | `semantic` or `fixed` |
| `EKIS_CHUNK_MAX_TOKENS` | 320 | Cannot exceed the model limit |
| `EKIS_CHUNK_OVERLAP_TOKENS` | 50 | Repeated between neighbouring chunks |
| `EKIS_CHUNK_MIN_TOKENS` | 80 | No topic or heading cut before this size |
| `EKIS_CHUNK_BREAKPOINT_PERCENTILE` | 10 | How sharp a similarity drop must be |
| `EKIS_CHUNK_BREAKPOINT_WINDOW` | 3 | Sentences compared on each side |
| `EKIS_CANDIDATE_POOL` | 100 | Chunks taken from each search |
| `EKIS_RERANK_DEPTH` | 50 | Fused chunks that are re-ranked |
| `EKIS_RRF_K` | 60 | Fusion constant |
| `EKIS_MAX_CHUNKS_PER_DOC` | 3 | Most chunks one document may contribute to a result list |
| `EKIS_BM25_K1` / `EKIS_BM25_B` | 1.2 / 0.75 | Standard Lucene values, not tuned |
| `EKIS_CACHE` | off | Result cache |
| `EKIS_DEBUG_ENABLED` | off (v1: on) | Debug files |

Numeric defaults are starting values, not tuned results. Any tuning must use development data, never test queries.

## 7. Agent pipeline

```mermaid
flowchart LR
    S((start)) --> G[guard: LlmAgent] --> C[check: function]
    C -- BLOCK --> X[refuse: function]
    C -- OK --> R[retrieve: function] --> W[writer: LlmAgent] --> V[verify citations: function]
```

`retrieve` reads the user's original message from session state, not the guard's output.

Tested with ADK 2.17.1 and a fake model (no API calls):

| Composition | Result |
|---|---|
| The notebook's chain, including the retriever's tool call, as `Workflow` edges | Works; `{user_query}` is filled |
| The graph above, allowed and blocked queries | Works; a blocked query never reaches the writer |
| An agent with `sub_agents` inside a `Workflow` | Works; control transfers to the child |
| A `Workflow` inside a `Workflow` | Works |
| A `Workflow` as a sub-agent of an `LlmAgent` | **Fails** with a validation error |

Consequences:

- v2 uses no `sub_agents`. No `LlmAgent` can delegate to the EKIS workflow as a sub-agent; the API calls it through a runner.
- A plain `LlmAgent` node sees only the previous node's output, not the conversation, so `retrieve` must pass everything the writer needs.
- A function node's result arrives in `event.output`, not `event.content`, so the caller must read both. The notebook's run loop reads only content.
- With `gemini-3.5-flash-lite` the writer returned the claim format on each successful call. Answers do not use the LLM cache.

## 8. Design choices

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
| Keep a fixed-size chunker | Shows whether semantic splitting earns its complexity | Semantic only | No baseline to compare against |

## 9. API compatibility

Kept: `/v1/health`, `/metrics`, `/v1/search`, `/v1/doc/{id}`, `/v1/reindex`, `/v1/ingest`, `/v1/agent/query`, `/query`, `/upload_file`, `/index_status`, `/health`.

Changes that need approval:

1. `/v1/search` keeps its fields but `score` becomes the final pipeline score. It adds `chunk_id` and a score per step.
2. New endpoint `POST /v1/answer` for cited answers.
3. `writer_agent` answers change from joined excerpts to cited claims, with the excerpt behaviour kept when no LLM key is set.

## 10. Build order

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

## 11. Environment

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

v2 reads only `GEMINI_API_KEY` or `GOOGLE_API_KEY` from `.env`. It ignores `GEMINI_MODEL`, and never uses Vertex AI.

## 12. README claims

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
| 10 | Sub-millisecond retrieval | No. Embedding one query alone took a median 4.8 ms on an M5 | Remove; report measured times |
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
