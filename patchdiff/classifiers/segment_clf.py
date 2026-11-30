"""Segment classifier: [embedding | structural features] -> logistic regression (numpy only).

Also provides HeuristicClassifier, a no-training bootstrap so the pipeline runs before distillation.
"""
import numpy as np

from patchdiff.features import FEATURE_NAMES, featurize

N_STRUCT = len(FEATURE_NAMES)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class SegmentClassifier:
    def __init__(self, embed_model="", l2=1e-3, epochs=500, lr=0.5):
        self.embed_model, self.l2, self.epochs, self.lr = embed_model, l2, epochs, lr
        self.w = self.b = self.mu = self.sd = None

    # --- features ---
    @staticmethod
    def raw_features(segs, embedder):
        emb = embedder.embed_docs([s.context for s in segs])
        struct = np.asarray([featurize(s) for s in segs], dtype=np.float32)
        return np.hstack([emb, struct])

    def _z(self, X):
        Z = X.astype(np.float64).copy()
        Z[:, -N_STRUCT:] = (Z[:, -N_STRUCT:] - self.mu) / self.sd
        return Z

    # --- training / inference ---
    def fit(self, X, y):
        y = np.asarray(y, dtype=np.float64)
        S = X[:, -N_STRUCT:].astype(np.float64)
        self.mu, self.sd = S.mean(0), S.std(0) + 1e-6
        Z = self._z(X)
        n, d = Z.shape
        pos = float(y.mean())
        sw = np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos)) if 0 < pos < 1 else np.ones(n)
        w, b = np.zeros(d), 0.0
        for _ in range(self.epochs):
            g = (sigmoid(Z @ w + b) - y) * sw
            w -= self.lr * (Z.T @ g / n + self.l2 * w)
            b -= self.lr * g.mean()
        self.w, self.b = w, b
        return self

    def predict_proba_X(self, X):
        return sigmoid(self._z(X) @ self.w + self.b)

    def predict_proba(self, segs, embedder):
        if not segs:
            return np.zeros(0)
        return self.predict_proba_X(self.raw_features(segs, embedder))

    # --- persistence ---
    def save(self, path):
        np.savez_compressed(path, w=self.w, b=np.array(self.b), mu=self.mu, sd=self.sd,
                            embed_model=np.array(self.embed_model), feature_names=np.array(FEATURE_NAMES))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        if list(z["feature_names"]) != FEATURE_NAMES:
            raise ValueError("Model was trained with a different feature set; retrain it.")
        m = cls(embed_model=str(z["embed_model"]))
        m.w, m.b, m.mu, m.sd = z["w"], float(z["b"]), z["mu"], z["sd"]
        return m


class HeuristicClassifier:
    """Rule-of-thumb P(change) from structural features. No embeddings, no training."""
    embed_model = "heuristic"

    def predict_proba(self, segs, embedder=None):
        out = []
        for s in segs:
            f = dict(zip(FEATURE_NAMES, featurize(s)))
            z = (-1.4 + 1.3 * max(f["has_from_to"], f["has_arrow"]) + 0.9 * min(f["change_verbs"], 2)
                 + 0.8 * min(f["fix_verbs"], 2) + 0.6 * min(f["new_verbs"], 2) + 0.4 * min(f["n_numbers"], 3)
                 - 1.5 * f["has_url"] - 1.2 * min(f["promo_words"], 2) - 1.2 * f["header_like"]
                 + 1.0 * f["section_change"] - 1.5 * f["section_nonchange"])
            out.append(float(sigmoid(z)))
        return np.asarray(out)
