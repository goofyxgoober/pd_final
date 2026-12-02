"""Dense retrieval support: in-memory cosine index (Phase 1 / evaluation)
and direct pgvector SQL retrieval using HNSW vector_cosine_ops.
"""
import numpy as np

from patchdiff.embeddings import store


class DenseIndex:
    def __init__(self, matrix, has_vec=None):
        m = np.asarray(matrix, dtype=np.float32)
        self.M = m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-9, None) if m.size else m
        self.has_vec = np.ones(len(m), dtype=bool) if has_vec is None else np.asarray(has_vec, dtype=bool)

    def __len__(self):
        return len(self.M)

    def search(self, qvec, k=50, allow=None):
        """Indices of the top-k rows by cosine similarity, best first. allow: optional boolean mask."""
        if not len(self.M) or self.M.ndim != 2 or self.M.shape[1] != len(qvec):
            return []
        q = np.asarray(qvec, dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-9)
        sims = self.M @ q
        valid = self.has_vec if allow is None else (self.has_vec & np.asarray(allow, dtype=bool))
        sims = np.where(valid, sims, -np.inf)
        kk = min(k, int(valid.sum()))
        if kk <= 0:
            return []
        top = np.argpartition(-sims, kk - 1)[:kk]
        return [int(i) for i in top[np.argsort(-sims[top])]]


def pgvector_dense_search(conn, qvec, model, k=50, appid=None, change_type=None):
    """Retrieve top-k record_ids and cosine similarities directly via pgvector HNSW in Postgres."""
    # Escape % in store.SEARCHABLE because psycopg parses placeholders whenever params are passed.
    searchable = store.SEARCHABLE.replace("%", "%%")
    sql = f"""
    SELECT r.record_id, (1 - (e.vec <=> %(q)s)) AS sim
    FROM embeddings e
    JOIN records r USING (record_id)
    WHERE e.model = %(model)s
      AND ({searchable})
      AND (%(appid)s::text IS NULL OR r.appid = %(appid)s)
      AND (%(ctype)s::text IS NULL OR r.change_type = %(ctype)s)
    ORDER BY e.vec <=> %(q)s
    LIMIT %(n)s;
    """
    params = {
        "q": np.asarray(qvec, dtype=np.float32),
        "model": model,
        "appid": str(appid) if appid is not None else None,
        "ctype": change_type,
        "n": k,
    }
    return conn.execute(sql, params).fetchall()
