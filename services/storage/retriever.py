# services/storage/retriever.py
from services.retrieval.pipeline import get_service


# -------------------------
#  Utility Functions
# -------------------------

def format_api_response(query, results):
    """
    Wrap retriever output into clean JSON structure.
    """
    return {
        "query": query,
        "count": len(results),
        "results": results
    }


def normalize_soft(sim, min_sim=-1.0, max_sim=1.0):
    """
    Convert cosine sim (-1..1) to 0..1 for easier UI representation.
    """
    s = (sim - min_sim) / (max_sim - min_sim)
    return round(max(0.0, min(1.0, s)), 4)


# -------------------------
#  Vector search
# -------------------------

def search_query(query, k=5):
    """
    Cosine search over chunks. rerank_score is the cosine, so min_score keeps its v1 meaning.
    """
    return [
        {
            "rank": r.rank,
            "raw_score": r.scores["vector"],
            "score": normalize_soft(r.scores["vector"]),
            "rerank_score": round(r.scores["vector"], 6),
            "rerank_norm": normalize_soft(r.scores["vector"]),
            "doc_id": r.doc_id,
            "chunk_id": r.chunk_id,
            "filename": r.metadata.get("filename"),
            "text": r.text,
        }
        for r in get_service().search(query, top_k=k, use_rerank=False, method="vector")
    ]


# -------------------------
#  Filtering
# -------------------------

def apply_filters(results, filename=None, filetype=None, min_score=None, max_results=None):
    """
    Filter results by metadata or score.
    Uses rerank_norm (0..1) for min_score so thresholds are intuitive.
    """
    filtered = results

    if filename:
        filtered = [r for r in filtered if r.get("filename") == filename]

    if filetype:
        filtered = [r for r in filtered if r.get("filename", "").lower().endswith(filetype.lower())]

    # Use rerank_norm (0..1) for min_score filtering (more intuitive)
    if min_score is not None:
        filtered = [r for r in filtered if r.get("rerank_norm", 0) >= float(min_score)]

    if max_results is not None:
        filtered = filtered[:max_results]

    return filtered



# -------------------------
#  High-level Retriever
# -------------------------

def retrieve(
    query,
    k=5,
    filename=None,
    filetype=None,
    min_score=None,
    max_results=None
):
    """
    Full high-level retriever:
    - FAISS vector search over chunks
    - Metadata filtering
    - API-style structured response
    """

    if not query or not query.strip():
        return format_api_response(query, [])

    try:
        results = search_query(query, k)

        results = apply_filters(
            results,
            filename=filename,
            filetype=filetype,
            min_score=min_score,
            max_results=max_results
        )

        final = [r for r in results if r["text"]]

        return format_api_response(query, final)

    except Exception as e:
        print(f"[Retriever Error] {e}")
        return format_api_response(query, [])
