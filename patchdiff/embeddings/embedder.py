"""fastembed (ONNX) wrapper. Docs and queries use the same model; vectors are L2-normalised float32."""
import numpy as np

from patchdiff import config


def record_embed_text(r):
    """Text embedded for a record. Includes LLM-extracted fields so the vector carries normalised meaning."""
    g = lambda k: (r[k] if r[k] is not None else "")
    return f"{g('game')} | {g('item')} | {g('stat')} | {g('change_type')} | {g('full_text')}"


def _norm(m):
    return m / np.clip(np.linalg.norm(m, axis=-1, keepdims=True), 1e-9, None)


class Embedder:
    def __init__(self, model=None, cache_dir=None, cache_size=512):
        self.model_name = model or config.EMBED_MODEL
        self.cache_dir = cache_dir or config.EMBED_CACHE_DIR
        self._model = None
        self._qcache, self._cache_size = {}, cache_size

    def _load(self):
        if self._model is None:
            from fastembed import TextEmbedding
            self._model = TextEmbedding(self.model_name, cache_dir=self.cache_dir)
        return self._model

    @property
    def dim(self):
        return int(self.embed_docs(["probe"]).shape[1])

    def embed_docs(self, texts, batch_size=64):
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vecs = list(self._load().embed(list(texts), batch_size=batch_size))
        return _norm(np.asarray(vecs, dtype=np.float32))

    def embed_query(self, text):
        key = text.strip().lower()
        if key in self._qcache:
            return self._qcache[key]
        m = self._load()
        gen = m.query_embed([text]) if hasattr(m, "query_embed") else m.embed([text])
        vec = _norm(np.asarray(next(iter(gen)), dtype=np.float32))
        if len(self._qcache) >= self._cache_size:
            self._qcache.pop(next(iter(self._qcache)))
        self._qcache[key] = vec
        return vec
