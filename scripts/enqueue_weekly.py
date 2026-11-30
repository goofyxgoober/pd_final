"""Enqueue an incremental refresh for every tracked game.

Run from cron / EventBridge-triggered task: python scripts/enqueue_weekly.py [--dsn <url>]
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from patchdiff import config
from patchdiff.db import connect, migrate
from patchdiff.jobs import queue

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", default=config.DATABASE_URL)
    args = ap.parse_args()
    conn = migrate(connect(args.dsn))
    n = 0
    for g in conn.execute("SELECT appid, name FROM games WHERE status IN ('ready', 'failed')").fetchall():
        if not queue.active_job_for_appid(conn, g["appid"]):
            queue.create_job(conn, g["appid"], game=g["name"], client_ip="cron")
            n += 1
    print(f"enqueued {n} refresh job(s)")
