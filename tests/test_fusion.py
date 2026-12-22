"""Rank fusion: the expected numbers are worked out from 1 / (60 + rank)."""
import pytest

from services.retrieval.config import Settings
from services.retrieval.fusion import reciprocal_rank_fusion
from services.retrieval.pipeline import SearchService
from tests.conftest import make_settings


def test_scores_and_order_match_the_hand_calculation():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "a", "d"]], k=60)
    # a: 1/61 + 1/62, c: 1/63 + 1/61, b: 1/62, d: 1/63
    assert [item for item, _ in fused] == ["a", "c", "b", "d"]
    assert [score for _, score in fused] == pytest.approx([1 / 61 + 1 / 62, 1 / 63 + 1 / 61, 1 / 62, 1 / 63])


def test_one_ranking_keeps_its_order_and_ties_break_by_key():
    assert [i for i, _ in reciprocal_rank_fusion([["z", "y", "x"]])] == ["z", "y", "x"]
    assert [i for i, _ in reciprocal_rank_fusion([["b"], ["a"]])] == ["a", "b"]


def test_hybrid_search_combines_both_searches(service):
    query = "data residency records"
    hybrid = service.search(query, top_k=10, use_rerank=False)
    ranks = {m: [r.chunk_id for r in service.search(query, top_k=10, use_rerank=False, method=m)]
             for m in ("vector", "bm25")}
    expected = reciprocal_rank_fusion(list(ranks.values()), 60)
    assert [(r.chunk_id, r.score) for r in hybrid] == expected
    assert hybrid[0].scores["vector"] is not None and hybrid[0].scores["bm25"] is not None


@pytest.mark.parametrize("vector, bm25, used", [(True, False, "vector"), (False, True, "bm25")])
def test_switching_a_search_off_leaves_the_other(tmp_path, vector, bm25, used):
    service = SearchService(make_settings(tmp_path, vector=vector, bm25=bm25))
    service.rebuild()
    top = service.search("data residency records")[0]
    assert top.scores[used] is not None and top.scores["bm25" if used == "vector" else "vector"] is None


def test_both_searches_cannot_be_off():
    with pytest.raises(ValueError):
        Settings(vector=False, bm25=False)
