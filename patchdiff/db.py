"""Postgres + Supabase (pgvector) connection helper, connection pooling, and migrations.

Uses psycopg v3 and psycopg_pool, with dict_row as the row factory and
pgvector.psycopg for native NumPy array vector serialization.
"""
import time
from contextlib import contextmanager
from pathlib import Path

import pgvector.psycopg
import psycopg
from psycopg.rows import dict_row

try:
    from psycopg_pool import ConnectionPool
except ImportError:
    ConnectionPool = None

from patchdiff import config

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "supabase" / "migrations"


def configure_connection(conn):
    """Register pgvector types and convenience helpers on newly established connections."""
    try:
        pgvector.psycopg.register_vector(conn)
    except Exception:  # noqa: BLE001, S110
        # If vector extension has not yet been enabled during initial bootstrap
        pass
    if not hasattr(conn, "executemany"):
        def _executemany(query, params_seq):
            with conn.cursor() as cur:
                return cur.executemany(query, params_seq)
        conn.executemany = _executemany


def connect(dsn=None, autocommit=True, prepare_threshold=None):
    """Establish a direct/session-mode psycopg connection.
    
    prepare_threshold=None disables prepared statements (required for Supabase
    transaction pooler on port 6543).
    """
    conn_str = dsn or config.DATABASE_URL
    if not conn_str:
        raise ValueError("DATABASE_URL is not set. Please set DATABASE_URL in .env or pass dsn.")
    conn = psycopg.connect(
        conn_str,
        row_factory=dict_row,
        autocommit=autocommit,
        prepare_threshold=prepare_threshold,
    )
    configure_connection(conn)
    return conn


def get_pool(dsn=None, min_size=None, max_size=None, prepare_threshold=None):
    """Create a thread-safe psycopg ConnectionPool for the web application."""
    conn_str = dsn or config.DATABASE_URL
    if not conn_str:
        raise ValueError("DATABASE_URL is not set. Please set DATABASE_URL in .env or pass dsn.")
    min_size = min_size if min_size is not None else config.DB_POOL_MIN
    max_size = max_size if max_size is not None else config.DB_POOL_MAX
    
    pool = ConnectionPool(
        conn_str,
        min_size=min_size,
        max_size=max_size,
        configure=configure_connection,
        kwargs={
            "row_factory": dict_row,
            "prepare_threshold": prepare_threshold,
        },
    )
    return pool


@contextmanager
def transaction(conn):
    """Managed transaction context. Works with psycopg v3."""
    with conn.transaction():
        yield conn


def migrate(conn):
    """Apply versioned SQL migration files from supabase/migrations/."""
    if not MIGRATIONS_DIR.exists():
        return conn

    migration_files = sorted(MIGRATIONS_DIR.glob("*.sql"))
    for mf in migration_files:
        sql = mf.read_text(encoding="utf-8")
        with conn.transaction():
            conn.execute(sql)
    # Ensure vector types are registered if extension was created
    configure_connection(conn)
    return conn


def get_meta(conn, key, default=None):
    row = conn.execute("SELECT value FROM meta WHERE key = %s", (key,)).fetchone()
    return row["value"] if row else default


def set_meta(conn, key, value):
    conn.execute(
        "INSERT INTO meta(key, value) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
        (key, str(value)),
    )


def bump_index_version(conn):
    set_meta(conn, "index_version", f"{time.time():.6f}")
