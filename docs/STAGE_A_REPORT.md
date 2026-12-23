# Stage A report (branch `ekis-v2`, nothing pushed)

## Works
- Public README fix: branch `readme-v1-fix` (off `main`, 1 commit). Its `uvicorn` command ran from a clean shell.
- Fresh clone of `ekis-v2`, clean shell, clean install:
```
$ uvicorn api.retriever_api:app        (no index yet)
IndexMismatchError: No index at storage/index. Rebuild with: python -m services.retrieval build
$ python -m services.retrieval build
OK: 6 documents, 656 chunks, 656 vectors
$ python -m pytest -q
64 passed
$ curl /v1/search  "waterfall model"
sample_test_document.pdf  rank 1  score 9.08   (v1 returned empty text)
```
- After that, 3 endpoint tests were added: `python -m pytest -q` → `67 passed`.
- BM25: `python -m services.retrieval search "..." --method bm25`
- Original data and index files are unchanged (checksums). Backup: `storage/backups/pre_stageA_20261222.tar.gz`.

## Not tested or not done
- Search quality: nothing measured. Passing tests say nothing about ranking quality.
- `/v1/search` does **not** use BM25 yet; fusion is a later stage.
- Heading detection is noisy: footnotes such as "10 National Health Policy 2015 Draft" count as headings.
- Not tried: two processes writing at once, Windows, large collections, `.docx` upload.
- Old one-off scripts still write the old index files, which nothing reads now.

## Decisions I made
- Topic cuts compare 3 sentences each side. Comparing single sentences cut in the wrong place.
- Full-chunk re-ranking was done now (planned for Stage 6): the old code read only 300 characters.
- BM25 is rebuilt in memory on load. k1=1.2, b=0.75, not tuned.
- Fixed a path traversal in both upload endpoints.
- Removed the README's Vertex AI badge too; no code deploys there.
- `openai` is not listed: only the superseded `rebuild_embeddings.py` imports it, and it needs a paid key.
- `/v1/reindex` still drops documents with no PDF in `uploads/`, as v1 did (it backs up first).

## Step 2: foundations
The index now records which model, chunk settings and documents built it. If any of these differ, the server refuses to start instead of returning wrong results. The silent fallback to made-up vectors is gone.
**Professor:** Why is refusing to start better than rebuilding the index automatically?

## Step 3: chunking
Documents are cut into pieces of at most 320 tokens, counted by the embedding model's own tokenizer, so nothing is cut off unseen. Semantic mode cuts at headings, paragraphs and topic changes; fixed mode cuts every N tokens. A test checks that each character is in some chunk and no chunk is too long.
**Professor:** What evidence would show that semantic chunking is worth it over fixed windows?

## Step 4: BM25
BM25 scores keyword matches, giving rare words more weight than common ones. It also discounts long chunks and repeated words, which a word count does not. Its test compares the library with scores worked out by hand from the formula.
**Professor:** What do `k1` and `b` control, and why did you choose these values?
