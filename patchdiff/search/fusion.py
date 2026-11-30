"""Reciprocal Rank Fusion."""


def rrf(rankings, k=60, weights=None):
    """rankings: list of ranked id lists (best first). Returns [(id, fused_score)] best first."""
    weights = weights or [1.0] * len(rankings)
    scores = {}
    for w, ranking in zip(weights, rankings):
        for rank, doc in enumerate(ranking):
            scores[doc] = scores.get(doc, 0.0) + w / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
