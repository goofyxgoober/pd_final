"""AWS Lambda handler for PatchDiff search service behind API Gateway HTTP API (v2)."""
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

# Add project root to sys.path so patchdiff is importable
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)

# Empty globals at module scope
_conn = None
_state = None
_db_url = None
_cold_start = True


def _get_database_url() -> str:
    """Read DATABASE_URL from SSM Parameter Store (SecureString) or fallback env var."""
    global _db_url
    if _db_url:
        return _db_url

    param_name = os.getenv("DATABASE_URL_PARAM")
    if param_name:
        import boto3

        ssm = boto3.client("ssm")
        res = ssm.get_parameter(Name=param_name, WithDecryption=True)
        _db_url = res["Parameter"]["Value"]
        return _db_url

    _db_url = os.getenv("DATABASE_URL", "")
    if not _db_url:
        raise ValueError("DATABASE_URL_PARAM or DATABASE_URL must be configured")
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


def handler(event, context):
    """Entry point for API Gateway HTTP API v2."""
    global _cold_start
    is_cold = _cold_start
    _cold_start = False

    if not isinstance(event, dict):
        event = {}

    params = event.get("queryStringParameters") or {}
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
            "latencies": {
                "embed": round(latencies.get("embed", 0.0), 6),
                "bm25": round(latencies.get("bm25", 0.0), 6),
                "dense": round(latencies.get("dense", 0.0), 6),
                "fusion": round(latencies.get("fusion", 0.0), 6),
                "total": round(latencies.get("total", 0.0), 6),
            },
        }
        print(json.dumps(log_entry))

        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps(res),
        }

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
            return {
                "statusCode": e.status_code,
                "headers": {"Content-Type": "application/json"},
                "body": json.dumps({"error": e.message}),
            }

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
        return {
            "statusCode": 500,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": "Internal Server Error"}),
        }
