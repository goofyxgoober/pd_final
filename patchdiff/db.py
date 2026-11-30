"""SQLite connection helper and idempotent migrations.

Adds to the existing `records` table (segment-classifier columns) and creates
`jobs`, `games`, `embeddings`, `meta`. Safe to run repeatedly.
"""
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from patchdiff.config import DB_PATH

DDL = """
CREATE TABLE IF NOT EXISTS records (
  record_id TEXT PRIMARY KEY, appid TEXT, game TEXT, gid TEXT, url TEXT, date TEXT,
  post_title TEXT, version TEXT, section TEXT, parent TEXT, text TEXT, full_text TEXT,
  item TEXT, item_canon TEXT, stat TEXT, change_type TEXT, old_value TEXT, new_value TEXT,
  validated INTEGER DEFAULT 0, flags TEXT DEFAULT '', extracted INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS jobs (
  job_id TEXT PRIMARY KEY, appid TEXT NOT NULL, game TEXT DEFAULT '',
  status TEXT NOT NULL,            -- queued | running | done | failed
  stage TEXT DEFAULT '', done INTEGER DEFAULT 0, total INTEGER DEFAULT 0,
  stages_json TEXT DEFAULT '{}', error TEXT DEFAULT '', params_json TEXT DEFAULT '{}',
  client_ip TEXT DEFAULT '', created_at TEXT, started_at TEXT, finished_at TEXT, heartbeat_at TEXT
);
CREATE TABLE IF NOT EXISTS games (
  appid TEXT PRIMARY KEY, name TEXT, slug TEXT,
  status TEXT DEFAULT 'pending',   -- pending | ingesting | ready | failed
  last_job_id TEXT, last_synced_at TEXT
);
CREATE TABLE IF NOT EXISTS embeddings (
  record_id TEXT NOT NULL, model TEXT NOT NULL, dim INTEGER NOT NULL, vec BLOB NOT NULL,
  PRIMARY KEY (record_id, model)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""

NEW_RECORD_COLUMNS = {
    "seg_idx": "INTEGER",    # position of the segment within its post
    "seg_pos": "REAL",       # seg_idx normalised to [0, 1]
    "depth": "INTEGER",      # bullet nesting depth
    "seg_label": "TEXT",     # 'change' | 'non_change' | NULL (unclassified / legacy)
    "seg_score": "REAL",     # smoothed P(change)
    "seg_source": "TEXT",    # 'student' | 'llm_fallback' | 'heuristic'
}

INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_records_appid ON records(appid)",
    "CREATE INDEX IF NOT EXISTS idx_records_gid ON records(gid)",
    "CREATE INDEX IF NOT EXISTS idx_records_state ON records(extracted, seg_label)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_appid ON jobs(appid)",
]


def connect(path=None):
    path = str(path or DB_PATH)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30, isolation_level=None)  # autocommit; explicit BEGIN
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


@contextmanager
def transaction(conn):
    """BEGIN IMMEDIATE ... COMMIT. Do not nest."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def migrate(conn):
    conn.executescript(DDL)
    have = {r["name"] for r in conn.execute("PRAGMA table_info(records)")}
    for col, typ in NEW_RECORD_COLUMNS.items():
        if col not in have:
            conn.execute(f"ALTER TABLE records ADD COLUMN {col} {typ}")
    for stmt in INDEXES:
        conn.execute(stmt)
    return conn


def get_meta(conn, key, default=None):
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row["value"] if row else default


def set_meta(conn, key, value):
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, str(value)))


def bump_index_version(conn):
    import time
    set_meta(conn, "index_version", f"{time.time():.6f}")
