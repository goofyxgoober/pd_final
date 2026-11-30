"""Owns the in-memory indexes; reloads when the worker bumps meta.index_version."""
import threading

from patchdiff.db import get_meta
from patchdiff.embeddings import store
from patchdiff.search.dense import DenseIndex
from patchdiff.search.hybrid import HybridSearcher


class IndexManager:
    def __init__(self, conn_factory, embedder=None):
        self.conn_factory, self.embedder = conn_factory, embedder
        self.records, self.searcher, self.version = [], None, None
        self._lock = threading.Lock()

    def maybe_reload(self):
        conn = self.conn_factory()
        try:
            v = get_meta(conn, "index_version", "0")
            if v == self.version and self.searcher is not None:
                return False
            with self._lock:
                self._build(conn, v)
            return True
        finally:
            conn.close()

    def _build(self, conn, version):
        from patchdiff.bm25 import BM25
        rows = conn.execute(f"SELECT * FROM records WHERE {store.SEARCHABLE}").fetchall()
        records = [dict(r) for r in rows]
        bm25 = BM25().fit(records)
        dense = None
        if self.embedder is not None:
            mat, mask = store.load_matrix(conn, self.embedder.model_name, [r["record_id"] for r in records])
            dense = DenseIndex(mat, mask) if mat.shape[1] else None
        self.records, self.searcher, self.version = records, HybridSearcher(bm25, dense, self.embedder), version
