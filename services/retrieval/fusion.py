"""Reciprocal rank fusion (Cormack et al., 2009). Uses ranks, so the two score scales never meet."""


def reciprocal_rank_fusion(rankings: list[list], k: int = 60, tie_key=None) -> list[tuple]:
    """
    Each ranking is a list of items, best first. score(item) = sum of 1 / (k + rank) over the
    rankings that contain it, with rank starting at 1. Returns (item, score), best first.
    """
    scores: dict = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    tie_key = tie_key or (lambda item: item)
    return sorted(scores.items(), key=lambda pair: (-pair[1], tie_key(pair[0])))
