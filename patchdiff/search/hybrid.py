"""BM25 + dense retrieval fused with RRF. Dense failure degrades gracefully to BM25-only."""
import heapq
import logging

from patchdiff.search.fusion import rrf

log = logging.getLogger(__name__)


class HybridSearcher:
    def __init__(self, bm25, dense, embedder, pool=50, rrf_k=60, weights=(1.0, 1.0)):
        self.bm25, self.dense, self.embedder = bm25, dense, embedder
        self.pool, self.rrf_k, self.weights = pool, rrf_k, list(weights)

    def bm25_rank(self, query, allow=None):
        from patchdiff.preprocess import tokenize
        tokens = tokenize(query)
        if not tokens:
            return []
        n = len(self.bm25.lens)
        scored = ((self.bm25.score(tokens, i), i) for i in range(n) if allow is None or allow[i])
        return [i for s, i in heapq.nlargest(self.pool, scored) if s > 0]

    def dense_rank(self, raw_query, allow=None):
        if self.dense is None or self.embedder is None or len(self.dense) == 0:
            return []
        try:
            return self.dense.search(self.embedder.embed_query(raw_query), k=self.pool, allow=allow)
        except Exception as e:  # noqa: BLE001 - dense is optional; degrade to BM25
            log.warning("dense retrieval failed, falling back to BM25: %s", e)
            return []

    def search(self, raw_query, expanded_query=None, k=10, allow=None, mode="hybrid"):
        """Returns [(record_index, score)]. BM25 gets the synonym-expanded query; dense gets the raw one."""
        bm = self.bm25_rank(expanded_query or raw_query, allow) if mode in ("hybrid", "bm25") else []
        dn = self.dense_rank(raw_query, allow) if mode in ("hybrid", "dense") else []
        return rrf([bm, dn], k=self.rrf_k, weights=self.weights)[:k]
