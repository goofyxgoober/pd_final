"""Enqueue an incremental refresh for every tracked game (replaces the Lambda ingest's old role).

Run from cron / EventBridge-triggered task: python scripts/enqueue_weekly.py
"""
from patchdiff.db import connect, migrate
from patchdiff.jobs import queue

if __name__ == "__main__":
    conn = migrate(connect())
    n = 0
    for g in conn.execute("SELECT appid, name FROM games WHERE status IN ('ready','failed')").fetchall():
        if not queue.active_job_for_appid(conn, g["appid"]):
            queue.create_job(conn, g["appid"], game=g["name"], client_ip="cron")
            n += 1
    print(f"enqueued {n} refresh job(s)")
