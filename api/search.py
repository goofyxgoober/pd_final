"""Vercel Serverless Function handler for PatchDiff search service."""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import hashlib
import json
import logging
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler
from pathlib import Path

# Add project root to sys.path so patchdiff is importable
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)

# Module-level singletons and synchronization primitives
_conn = None
_state = None
_db_url = None
_cold_start = True
_conn_lock = threading.Lock()
_search_lock = threading.Lock()


def _get_database_url() -> str:
    """Read DATABASE_URL from environment variable."""
    global _db_url
    if _db_url:
        return _db_url

    from patchdiff import config

    _db_url = os.getenv("DATABASE_URL", config.DATABASE_URL)
    if not _db_url:
        raise ValueError("DATABASE_URL must be configured")
    return _db_url


def _create_connection():
    """Create a single plain psycopg connection with prepare_threshold=None, autocommit=True, and pgvector."""
    import pgvector.psycopg
    import psycopg
    from psycopg.rows import dict_row

    db_url = _get_database_url()
    conn = psycopg.connect(
        db_url,
        row_factory=dict_row,
        autocommit=True,
        prepare_threshold=None,
    )
    try:
        pgvector.psycopg.register_vector(conn)
    except Exception as e:  # noqa: BLE001
        log.warning("pgvector registration note: %s", e)
    return conn


def _get_connection():
    """Get active connection, reconnecting once if closed or broken."""
    global _conn
    with _conn_lock:
        if _conn is None or _conn.closed:
            _conn = _create_connection()
            return _conn

        try:
            _conn.execute("SELECT 1")
        except Exception as e:  # noqa: BLE001
            log.warning("Connection health check failed, reconnecting once: %s", e)
            try:
                _conn.close()
            except Exception:  # noqa: BLE001, S110
                pass
            _conn = _create_connection()
        return _conn


def _get_search_state(conn):
    """Lazy initialize SearchState, assert model matches, and return state."""
    global _state
    if _state is None:
        from patchdiff import config
        from patchdiff.embeddings.embedder import Embedder
        from patchdiff.search.service import SearchState, assert_model_matches

        embed_model = os.getenv("EMBED_MODEL", config.EMBED_MODEL)
        embed_cache = os.getenv("EMBED_CACHE_DIR", config.EMBED_CACHE_DIR)
        embedder = Embedder(model=embed_model, cache_dir=embed_cache)

        assert_model_matches(conn, embedder)
        _state = SearchState(embedder)

    _state.ensure_fresh(conn)
    return _state


def _hash_query(q: str) -> str:
    """Generate a short 8-char SHA-256 hash of the query text without revealing raw text."""
    return hashlib.sha256(q.encode("utf-8")).hexdigest()[:8]


def handle_search(params: dict):
    """Process search request, returning (status_code, headers, body_str)."""
    global _cold_start
    is_cold = _cold_start
    _cold_start = False

    if not isinstance(params, dict):
        params = {}

    q = params.get("q", "")
    q_str = str(q).strip() if q is not None else ""
    q_len = len(q_str)
    q_hash = _hash_query(q_str) if q_str else ""
    mode = params.get("mode", "hybrid")
    k_param = params.get("k", 10)

    try:
        from patchdiff.search.service import ValidationError, search, validate_params

        # Validate inputs first before acquiring database connection
        validate_params(params)

        # Threading lock around search call to safely handle Fluid compute concurrency
        with _search_lock:
            conn = _get_connection()
            state = _get_search_state(conn)
            res = search(params, conn, state)

        latencies = state.last_latencies or {}
        k_val = int(params.get("k", 10)) if str(params.get("k", 10)).isdigit() else 10
        k_clamped = max(1, min(k_val, 50))
        result_count = res.get("total", len(res.get("results", [])))

        # One structured JSON log line per request
        log_entry = {
            "mode": res.get("mode", mode),
            "k": k_clamped,
            "query_length": q_len,
            "query_hash": q_hash,
            "result_count": result_count,
            "cold_start": is_cold,
            "dense_fallback": bool(latencies.get("dense_fallback", False)),
            "latencies": {
                "embed": round(latencies.get("embed", 0.0), 6),
                "bm25": round(latencies.get("bm25", 0.0), 6),
                "dense": round(latencies.get("dense", 0.0), 6),
                "fusion": round(latencies.get("fusion", 0.0), 6),
                "total": round(latencies.get("total", 0.0), 6),
            },
        }
        print(json.dumps(log_entry))

        headers = {
            "Content-Type": "application/json",
            "Cache-Control": "public, s-maxage=60, stale-while-revalidate=300",
        }
        return 200, headers, json.dumps(res)

    except Exception as e:
        from patchdiff.search.service import ValidationError

        if isinstance(e, ValidationError):
            log_entry = {
                "mode": mode,
                "k": k_param,
                "query_length": q_len,
                "query_hash": q_hash,
                "cold_start": is_cold,
                "error": e.message,
                "statusCode": e.status_code,
            }
            print(json.dumps(log_entry))
            headers = {"Content-Type": "application/json"}
            return e.status_code, headers, json.dumps({"error": e.message})

        log.exception("Search handler internal error")
        log_entry = {
            "mode": mode,
            "k": k_param,
            "query_length": q_len,
            "query_hash": q_hash,
            "cold_start": is_cold,
            "error": "Internal Server Error",
            "statusCode": 500,
        }
        print(json.dumps(log_entry))
        headers = {"Content-Type": "application/json"}
        return 500, headers, json.dumps({"error": "Internal Server Error"})


class handler(BaseHTTPRequestHandler):
    """Vercel Python Function entrypoint."""

    def do_GET(self):
        parsed = urllib.parse.urlsplit(self.path)
        raw_params = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
        params = {k: v[0] for k, v in raw_params.items()}

        status_code, headers, body_str = handle_search(params)

        self.send_response(status_code)
        for k, v in headers.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body_str.encode("utf-8"))

    def log_message(self, format, *args):
        # Structured log lines are emitted as JSON in handle_search
        pass
