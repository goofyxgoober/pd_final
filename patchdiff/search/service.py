"""Search service shared between dev server and Lambda/Vercel handler."""
import re
import threading
import time
from datetime import date

from patchdiff.db import get_meta
from patchdiff.embeddings import store
from patchdiff.preprocess import tokenize
from patchdiff.search.dense import DenseIndex
from patchdiff.search.hybrid import HybridSearcher

EXPANSIONS = {
    "nerf": ["reduced", "decreased", "lowered"],
    "buff": ["increased", "improved", "raised"],
    "cd": ["cooldown"],
    "dmg": ["damage"],
    "hp": ["health"],
    "ms": ["movement", "speed"],
}

_GAME_REGEX = re.compile(r"^[a-z0-9-]{1,64}$")
_ISO_DATE_REGEX = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_VALID_TYPES = ("buff", "nerf", "bug_fix", "new_content", "other")


class ValidationError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def expand(query: str) -> str:
    extra = [s for w in query.lower().split() for s in EXPANSIONS.get(w, [])]
    return " ".join([query, *extra])


def assert_model_matches(conn, embed_model):
    """Raise clear error if embed_model does not match the model stored in embeddings."""
    model_name = getattr(embed_model, "model_name", embed_model)
    rows = conn.execute("SELECT DISTINCT model FROM embeddings").fetchall()
    if rows:
        stored_models = [r["model"] for r in rows]
        if model_name not in stored_models:
            raise ValueError(
                f"Configured EMBED_MODEL '{model_name}' does not match model(s) stored in embeddings: {stored_models}"
            )


class SearchState:
    """Holds the in-memory indexes and embedder; refreshes on meta.index_version bump."""

    def __init__(self, embedder=None):
        self.embedder = embedder
        self.bm25 = None
        self.records = []
        self.dense = None
        self.searcher = None
        self.index_version = None
        self.last_version_check = 0.0
        self.last_latencies = {}
        self._lock = threading.Lock()

    def ensure_fresh(self, conn, min_interval=60):
        now = time.monotonic()
        if self.searcher is not None and (now - self.last_version_check) < min_interval:
            return False
        with self._lock:
            now = time.monotonic()
            if self.searcher is not None and (now - self.last_version_check) < min_interval:
                return False
            self.last_version_check = now
            v = get_meta(conn, "index_version", "0")
            if v == self.index_version and self.searcher is not None:
                return False
            self._build(conn, v)
            return True

    def _build(self, conn, version):
        from patchdiff.bm25 import BM25
        rows = conn.execute(f"SELECT * FROM records WHERE {store.SEARCHABLE}").fetchall()
        records = [dict(r) for r in rows]
        bm25 = BM25().fit(records)
        dense = None
        if self.embedder is not None:
            mat, mask = store.load_matrix(conn, self.embedder.model_name, [r["record_id"] for r in records])
            dense = DenseIndex(mat, mask) if mat.shape[1] else None
        self.records = records
        self.bm25 = bm25
        self.dense = dense
        self.searcher = HybridSearcher(bm25, dense, self.embedder)
        self.index_version = version


def validate_params(params: dict) -> dict:
    """Validate and normalize search input parameters."""
    if not isinstance(params, dict):
        params = {}

    q = params.get("q")
    if q is None:
        raise ValidationError("q is required", 400)
    q = str(q).strip()
    if not q:
        raise ValidationError("q is required", 400)
    if len(q) > 200:
        raise ValidationError("Query length must be at most 200 characters", 400)

    mode = params.get("mode", "hybrid")
    if mode not in ("hybrid", "bm25", "dense"):
        raise ValidationError("mode must be hybrid, bm25 or dense", 400)

    k_val = params.get("k", 10)
    if k_val is None or k_val == "":
        k = 10
    else:
        try:
            k = int(k_val)
        except (ValueError, TypeError):
            raise ValidationError("k must be an integer", 400)
    k = max(1, min(k, 50))

    out = {"q": q, "mode": mode, "k": k}

    # Optional game filter
    game = params.get("game")
    if game is not None and str(game).strip():
        game_str = str(game).strip()
        if not _GAME_REGEX.match(game_str):
            raise ValidationError("game must match ^[a-z0-9-]{1,64}$", 400)
        out["game"] = game_str
    else:
        out["game"] = ""

    # Optional type filter
    ctype = params.get("type")
    if ctype is not None and str(ctype).strip():
        ctype_str = str(ctype).strip()
        if ctype_str not in _VALID_TYPES:
            raise ValidationError(
                f"type must be one of {', '.join(_VALID_TYPES)}", 400
            )
        out["type"] = ctype_str
    else:
        out["type"] = ""

    # Optional from date filter
    from_raw = params.get("from")
    from_date = None
    if from_raw is not None and str(from_raw).strip():
        from_str = str(from_raw).strip()
        if not _ISO_DATE_REGEX.match(from_str):
            raise ValidationError("from must be an ISO date (YYYY-MM-DD)", 400)
        try:
            from_date = date.fromisoformat(from_str)
        except ValueError:
            raise ValidationError("from must be a valid ISO date (YYYY-MM-DD)", 400)
        out["from"] = from_str
    else:
        out["from"] = ""

    # Optional to date filter
    to_raw = params.get("to")
    to_date = None
    if to_raw is not None and str(to_raw).strip():
        to_str = str(to_raw).strip()
        if not _ISO_DATE_REGEX.match(to_str):
            raise ValidationError("to must be an ISO date (YYYY-MM-DD)", 400)
        try:
            to_date = date.fromisoformat(to_str)
        except ValueError:
            raise ValidationError("to must be a valid ISO date (YYYY-MM-DD)", 400)
        out["to"] = to_str
    else:
        out["to"] = ""

    if from_date and to_date and from_date > to_date:
        raise ValidationError("from date must be less than or equal to to date", 400)

    return out


def search(params: dict, conn, state: SearchState) -> dict:
    """Execute search query with input validation, filtering, and result shaping."""
    validated = validate_params(params)
    q = validated["q"]
    mode = validated["mode"]
    k = validated["k"]
    game = validated["game"]
    ctype = validated["type"]
    from_date = validated["from"]
    to_date = validated["to"]

    state.ensure_fresh(conn)

    terms = tokenize(q)
    expanded_words = [s for w in q.lower().split() for s in EXPANSIONS.get(w, [])]
    seen_exp = set()
    query_words = set(q.lower().split())
    expanded_to = []
    for w in expanded_words:
        if w not in seen_exp and w not in query_words:
            seen_exp.add(w)
            expanded_to.append(w)

    if not state.records:
        return {
            "results": [],
            "total": 0,
            "mode": mode,
            "query": q,
            "terms": terms,
            "expanded_to": expanded_to,
            "note": "No indexed records yet. Add a game and let the worker finish.",
        }

    def _matches(r: dict) -> bool:
        if game and r.get("game") != game and r.get("appid") != game:
            return False
        if ctype and r.get("change_type") != ctype:
            return False
        if from_date:
            r_date = str(r.get("date") or "")
            if not r_date or r_date < from_date:
                return False
        if to_date:
            r_date = str(r.get("date") or "")
            if not r_date or r_date > to_date:
                return False
        return True

    allow = [_matches(r) for r in state.records]

    hits, latencies = state.searcher.search_with_latencies(q, expand(q), k=k, allow=allow, mode=mode)
    state.last_latencies = latencies

    cols = (
        "record_id", "game", "date", "version", "post_title", "section", "parent", "text",
        "item", "item_canon", "stat", "change_type", "old_value", "new_value",
        "validated", "flags", "extracted", "url"
    )
    results = [
        {
            **{
                c: (
                    str(state.records[i][c])
                    if c == "date" and state.records[i].get(c) is not None
                    else state.records[i].get(c)
                )
                for c in cols
            },
            "score": round(s, 5),
        }
        for i, s in hits
    ]
    return {
        "results": results,
        "total": len(results),
        "mode": mode,
        "query": q,
        "terms": terms,
        "expanded_to": expanded_to,
    }
