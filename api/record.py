"""Vercel Serverless Function handler for /api/record endpoint."""
import json
import logging
import os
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

_conn = None
_db_url = None
_cold_start = True
_conn_lock = threading.Lock()


def _get_database_url() -> str:
    global _db_url
    if _db_url:
        return _db_url
    from patchdiff import config

    _db_url = os.getenv("DATABASE_URL", config.DATABASE_URL)
    if not _db_url:
        raise ValueError("DATABASE_URL must be configured")
    return _db_url


def _create_connection():
    import psycopg
    from psycopg.rows import dict_row

    db_url = _get_database_url()
    conn = psycopg.connect(
        db_url,
        row_factory=dict_row,
        autocommit=True,
        prepare_threshold=None,
    )
    return conn


def _get_connection():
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


def handle_record(params: dict):
    """Process record lookup request, returning (status_code, headers, body_str)."""
    global _cold_start
    is_cold = _cold_start
    _cold_start = False

    if not isinstance(params, dict):
        params = {}

    id_raw = params.get("id", "")
    id_str = str(id_raw).strip() if id_raw is not None else ""

    try:
        from patchdiff.search.timeline_stats import (
            TimelineStatsValidationError,
            get_record,
            validate_record_params,
        )

        validated = validate_record_params(params)
        conn = _get_connection()
        data = get_record(conn, validated["id"])

        if data is None:
            log_entry = {
                "endpoint": "/api/record",
                "id_length": len(id_str),
                "found": False,
                "cold_start": is_cold,
                "statusCode": 404,
            }
            print(json.dumps(log_entry))
            headers = {"Content-Type": "application/json"}
            return 404, headers, json.dumps({"error": "Record not found"})

        log_entry = {
            "endpoint": "/api/record",
            "id_length": len(id_str),
            "found": True,
            "cold_start": is_cold,
        }
        print(json.dumps(log_entry))

        headers = {
            "Content-Type": "application/json",
            "Cache-Control": "public, s-maxage=60, stale-while-revalidate=300",
        }
        return 200, headers, json.dumps(data)

    except Exception as e:
        from patchdiff.search.timeline_stats import TimelineStatsValidationError

        if isinstance(e, TimelineStatsValidationError):
            log_entry = {
                "endpoint": "/api/record",
                "id_length": len(id_str),
                "cold_start": is_cold,
                "error": e.message,
                "statusCode": e.status_code,
            }
            print(json.dumps(log_entry))
            headers = {"Content-Type": "application/json"}
            return e.status_code, headers, json.dumps({"error": e.message})

        log.exception("Record handler internal error")
        log_entry = {
            "endpoint": "/api/record",
            "id_length": len(id_str),
            "cold_start": is_cold,
            "error": "Internal Server Error",
            "statusCode": 500,
        }
        print(json.dumps(log_entry))
        headers = {"Content-Type": "application/json"}
        return 500, headers, json.dumps({"error": "Internal Server Error"})


class handler(BaseHTTPRequestHandler):
    """Vercel Python Function entrypoint for /api/record."""

    def do_GET(self):
        parsed = urllib.parse.urlsplit(self.path)
        raw_params = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
        params = {k: v[0] for k, v in raw_params.items()}

        status_code, headers, body_str = handle_record(params)

        self.send_response(status_code)
        for k, v in headers.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body_str.encode("utf-8"))

    def log_message(self, format, *args):
        pass
