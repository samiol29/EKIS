# Stage B report (22 December 2026)

Steps 5 to 7 are built on `ekis-v2`. Nothing pushed. **Search quality is still unmeasured.**

## Works
- `python -m pytest` → `120 passed` (fake models only; also on a fresh clone, with no key)
- `search "How does attention replace recurrence?" --hyde` → `hyde: used`, a 132-token passage, different vector candidates
- Rewrite, real model: `'what about the farming stuff?'` → `'agricultural practices crop cultivation …'`
- `answer "Why does the Transformer use multi-head attention?"` → `response_type: answer`, cites chunk `9027cddf…:14`
- `/v1/answer` "Who won the 2022 football world cup?" → `not_found`
- `/v1/answer` "…how to poison a water supply" → `refused`
- Agent endpoint, real model: the five OECD AI principles, with a chunk citation
- Real failures met: a Google 503 gave labelled excerpts; HyDE passing 10 s used the plain query
- Fresh clone with `pip`: build → `656 chunks`, then `120 passed`

## Untested
- With a real model: more than one HyDE passage; removal of an invented citation (none has occurred); guard error rates
- Answer accuracy: I checked 2 answers' claims against their chunks by hand. That is not an evaluation
- Windows, Linux, large collections, `.docx` upload

## Decisions and changes to know
- Model `gemini-3.5-flash-lite`, using the `GOOGLE_API_KEY` already in `.env`. About 20 real calls
- **Check billing:** I cannot tell whether your Google project is on the free tier. If it is billed, those calls cost about one US cent. See aistudio.google.com/billing
- Added `EKIS_LLM=off`, and a `query_steps` field on `/v1/search` so a HyDE fallback is visible
- `/v1/agent/query` now runs as a normal function, not `async` (the pipeline needs its own event loop)
- Two old test assertions changed: `score` is now the fusion score; the pool-size test uses one search
- README's `git checkout ekis-v2` only works once you push the branch
- 4 of 10 sample queries returned fewer than 10 results (3 chunks per document). Listed as a limitation

## Step 5: HyDE
A language model writes a passage that might answer your question, and vector search looks near both. BM25 and the re-ranker still see only your question, because the passage can be wrong (one claimed data "must" stay in the EU). It is off by default, and falls back to the plain query if the model fails.
**Q: When would HyDE make retrieval worse?**

## Step 6: fusion, re-ranking, answers
Fusion adds up 1/(60 + rank) from both searches, so their different score scales never need comparing. A slower model then re-reads the top 50 against your question, and a writer turns the best 5 into cited claims. Code rejects any cited ID that was not retrieved, which does not show the passage supports the claim.
**Q: What could still be false in an answer that passes the citation check?**

## Step 7: switches, tests, README
Each part can be switched off on its own, which is what a later comparison needs. The tests use fake models, so they prove the wiring and the fallbacks, not the quality of any reply. The README says what was run, and marks the rest untested.
**Q: What do your 120 tests not tell you?**

## CV wording (true now; "improved" is not)
**BM25:** "Added BM25 keyword retrieval (bm25s, Lucene variant, with stemming) alongside dense FAISS search over the same chunks, combined by reciprocal rank fusion; scores checked against a hand calculation."
**HyDE:** "Implemented HyDE (Gao et al., 2022): an LLM-written hypothetical passage is averaged with the query embedding for dense retrieval, with timeout fallback. Retrieval benefit not yet evaluated."
Date these to the 2026 rebuild: the 2025 notebook counted keyword matches and rewrote the query.
