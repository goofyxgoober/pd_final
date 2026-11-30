"""Brute-force cosine retrieval over an in-memory matrix (fine up to ~1M vectors)."""
import numpy as np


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
