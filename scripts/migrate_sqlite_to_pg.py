"""Migrate PatchDiff v2 data from SQLite to Supabase (Postgres + pgvector).

Usage:
  python scripts/migrate_sqlite_to_pg.py --sqlite data/patchdiff.db --dsn "$DATABASE_URL"
"""
import argparse
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from patchdiff import config
from patchdiff.db import connect, migrate, transaction


def migrate_games(s_conn, p_conn):
    rows = s_conn.execute("SELECT * FROM games").fetchall()
    if not rows:
        return 0
    with transaction(p_conn):
        with p_conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO games (appid, name, slug, status, last_job_id, last_synced_at)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (appid) DO UPDATE SET
                    name = EXCLUDED.name,
                    slug = EXCLUDED.slug,
                    status = EXCLUDED.status,
                    last_job_id = EXCLUDED.last_job_id,
                    last_synced_at = EXCLUDED.last_synced_at
                """,
                [(r["appid"], r["name"] or "", r["slug"] or "", r["status"] or "pending",
                  r["last_job_id"], r["last_synced_at"]) for r in rows],
            )
    return len(rows)


def migrate_jobs(s_conn, p_conn, batch_size=500):
    rows = s_conn.execute("SELECT * FROM jobs").fetchall()
    total = len(rows)
    for i in range(0, total, batch_size):
        part = rows[i:i + batch_size]
        payload = []
        for r in part:
            st = r["stages_json"] if isinstance(r["stages_json"], str) else json.dumps(r["stages_json"] or {})
            pm = r["params_json"] if isinstance(r["params_json"], str) else json.dumps(r["params_json"] or {})
            payload.append((
                r["job_id"], r["appid"], r["game"] or "", r["status"] or "queued",
                r["stage"] or "", int(r["done"] or 0), int(r["total"] or 0),
                st, r["error"] or "", pm, r["client_ip"] or "",
                r["created_at"], r["started_at"], r["finished_at"], r["heartbeat_at"],
            ))
        with transaction(p_conn):
            with p_conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO jobs (job_id, appid, game, status, stage, done, total,
                                      stages_json, error, params_json, client_ip,
                                      created_at, started_at, finished_at, heartbeat_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (job_id) DO NOTHING
                    """,
                    payload,
                )
    return total


def migrate_records(s_conn, p_conn, batch_size=1000):
    cols = [
        "record_id", "appid", "game", "gid", "url", "date", "post_title", "version",
        "section", "parent", "text", "full_text", "seg_idx", "seg_pos", "depth",
        "seg_label", "seg_score", "seg_source", "item", "item_canon", "stat",
        "change_type", "old_value", "new_value", "validated", "flags", "extracted",
    ]
    have_cols = {c[1] for c in s_conn.execute("PRAGMA table_info(records)").fetchall()}
    select_cols = [c if c in have_cols else f"NULL AS {c}" for c in cols]
    
    rows = s_conn.execute(f"SELECT {', '.join(select_cols)} FROM records").fetchall()
    total = len(rows)
    for i in range(0, total, batch_size):
        part = rows[i:i + batch_size]
        payload = []
        for r in part:
            d = dict(r)
            date_val = d["date"] if d["date"] and len(str(d["date"]).strip()) >= 8 else None
            payload.append((
                d["record_id"], str(d["appid"]), d["game"] or "", str(d["gid"] or ""),
                d["url"] or "", date_val, d["post_title"] or "", d["version"] or "",
                d["section"] or "", d["parent"] or "", d["text"] or "", d["full_text"] or "",
                d["seg_idx"], d["seg_pos"], d["depth"], d["seg_label"], d["seg_score"],
                d["seg_source"], d["item"], d["item_canon"], d["stat"], d["change_type"],
                d["old_value"], d["new_value"], bool(d["validated"]), d["flags"] or "",
                bool(d["extracted"]),
            ))
        with transaction(p_conn):
            with p_conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO records (
                        record_id, appid, game, gid, url, date, post_title, version,
                        section, parent, text, full_text, seg_idx, seg_pos, depth,
                        seg_label, seg_score, seg_source, item, item_canon, stat,
                        change_type, old_value, new_value, validated, flags, extracted
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    ON CONFLICT (record_id) DO UPDATE SET
                        item = EXCLUDED.item,
                        item_canon = EXCLUDED.item_canon,
                        stat = EXCLUDED.stat,
                        change_type = EXCLUDED.change_type,
                        old_value = EXCLUDED.old_value,
                        new_value = EXCLUDED.new_value,
                        validated = EXCLUDED.validated,
                        flags = EXCLUDED.flags,
                        extracted = EXCLUDED.extracted
                    """,
                    payload,
                )
    return total


def migrate_embeddings(s_conn, p_conn, batch_size=500):
    rows = s_conn.execute("SELECT record_id, model, dim, vec FROM embeddings").fetchall()
    total = len(rows)
    for i in range(0, total, batch_size):
        part = rows[i:i + batch_size]
        payload = []
        for r in part:
            vec = np.frombuffer(r["vec"], dtype=np.float32)
            payload.append((r["record_id"], r["model"], vec))
        with transaction(p_conn):
            with p_conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO embeddings (record_id, model, vec)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (record_id, model) DO UPDATE SET vec = EXCLUDED.vec
                    """,
                    payload,
                )
    return total


def migrate_meta(s_conn, p_conn):
    rows = s_conn.execute("SELECT key, value FROM meta").fetchall()
    if not rows:
        return 0
    with transaction(p_conn):
        with p_conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO meta (key, value) VALUES (%s, %s)
                ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
                """,
                [(r["key"], r["value"]) for r in rows],
            )
    return len(rows)


def verify(s_conn, p_conn):
    tables = ["games", "jobs", "records", "embeddings", "meta"]
    print("\n--- Migration Verification ---")
    print(f"{'Table':<15} {'SQLite Count':<15} {'Postgres Count':<15} {'Status'}")
    print("-" * 55)
    all_ok = True
    for t in tables:
        s_cnt = s_conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        p_cnt = p_conn.execute(f"SELECT COUNT(*) AS cnt FROM {t}").fetchone()["cnt"]
        status = "MATCH" if s_cnt == p_cnt else f"DIFF ({p_cnt - s_cnt:+d})"
        if s_cnt != p_cnt:
            all_ok = False
        print(f"{t:<15} {s_cnt:<15} {p_cnt:<15} {status}")
    return all_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sqlite", default="data/patchdiff.db", help="Path to SQLite database")
    ap.add_argument("--dsn", default=config.DATABASE_URL, help="Target Postgres / Supabase connection URL")
    args = ap.parse_args()

    if not args.dsn:
        print("ERROR: DATABASE_URL is not set. Pass --dsn or set DATABASE_URL in .env.")
        sys.exit(1)

    print(f"Connecting to SQLite ({args.sqlite})...")
    s_conn = sqlite3.connect(args.sqlite)
    s_conn.row_factory = sqlite3.Row

    print("Connecting to Postgres & applying migrations...")
    p_conn = connect(args.dsn)
    migrate(p_conn)

    print("Migrating games...")
    n_games = migrate_games(s_conn, p_conn)
    print(f"  {n_games} games migrated.")

    print("Migrating jobs...")
    n_jobs = migrate_jobs(s_conn, p_conn)
    print(f"  {n_jobs} jobs migrated.")

    print("Migrating records...")
    n_records = migrate_records(s_conn, p_conn)
    print(f"  {n_records} records migrated.")

    print("Migrating embeddings (converting blobs to pgvector)...")
    n_embeds = migrate_embeddings(s_conn, p_conn)
    print(f"  {n_embeds} embeddings migrated.")

    print("Migrating meta...")
    n_meta = migrate_meta(s_conn, p_conn)
    print(f"  {n_meta} meta keys migrated.")

    ok = verify(s_conn, p_conn)
    s_conn.close()
    p_conn.close()
    if ok:
        print("\nAll data migrated and verified successfully!")
    else:
        print("\nMigration finished with row count discrepancies. Please check the logs above.")


if __name__ == "__main__":
    main()
