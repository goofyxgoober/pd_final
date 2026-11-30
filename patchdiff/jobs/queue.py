"""Postgres / Supabase job queue. A job = one game (appid).

Stages are idempotent, so jobs are resumable. Uses SKIP LOCKED for atomic
concurrency without table locking.
"""
from datetime import datetime
import json
import time
import uuid

from patchdiff.db import transaction

STAGES = ["scrape", "segment", "classify", "extract", "embed", "index"]
ACTIVE = ("queued", "running")


def _blank_stages():
    return {s: {"status": "pending", "done": 0, "total": 0} for s in STAGES}


def _row(row):
    if row is None:
        return None
    d = dict(row)
    stages = d.pop("stages_json", None)
    if isinstance(stages, str):
        d["stages"] = json.loads(stages or "{}")
    else:
        d["stages"] = stages or {}
    params = d.pop("params_json", None)
    if isinstance(params, str):
        d["params"] = json.loads(params or "{}")
    else:
        d["params"] = params or {}
    return d


def _iso(val):
    if val is None:
        return None
    return val.isoformat() if hasattr(val, "isoformat") else str(val)


def create_job(conn, appid, game="", client_ip="", params=None):
    job_id = uuid.uuid4().hex[:12]
    conn.execute(
        "INSERT INTO jobs(job_id, appid, game, status, stages_json, params_json, client_ip, created_at, heartbeat_at) "
        "VALUES (%s, %s, %s, 'queued', %s, %s, %s, now(), now())",
        (job_id, str(appid), game, json.dumps(_blank_stages()), json.dumps(params or {}), client_ip),
    )
    return job_id


def get_job(conn, job_id):
    row = conn.execute("SELECT * FROM jobs WHERE job_id = %s", (job_id,)).fetchone()
    return _row(row)


def latest_job_for_appid(conn, appid):
    row = conn.execute(
        "SELECT * FROM jobs WHERE appid = %s ORDER BY created_at DESC LIMIT 1",
        (str(appid),),
    ).fetchone()
    return _row(row)


def active_job_for_appid(conn, appid):
    row = conn.execute(
        "SELECT * FROM jobs WHERE appid = %s AND status IN ('queued', 'running') ORDER BY created_at LIMIT 1",
        (str(appid),),
    ).fetchone()
    return _row(row)


def queue_depth(conn):
    row = conn.execute("SELECT COUNT(*) AS cnt FROM jobs WHERE status IN ('queued', 'running')").fetchone()
    return row["cnt"] if row else 0


def recent_submissions(conn, ip, window_s=3600):
    row = conn.execute(
        "SELECT COUNT(*) AS cnt FROM jobs WHERE client_ip = %s AND created_at >= now() - make_interval(secs => %s)",
        (ip, float(window_s)),
    ).fetchone()
    return row["cnt"] if row else 0


def claim_next(conn):
    """Atomically move the oldest queued job to running using FOR UPDATE SKIP LOCKED and return it."""
    with transaction(conn):
        row = conn.execute(
            "UPDATE jobs SET status='running', started_at=COALESCE(started_at, now()), heartbeat_at=now() "
            "WHERE job_id = ( "
            "  SELECT job_id FROM jobs WHERE status='queued' "
            "  ORDER BY created_at "
            "  FOR UPDATE SKIP LOCKED "
            "  LIMIT 1 "
            ") "
            "RETURNING *"
        ).fetchone()
        return _row(row) if row else None


def set_stage(conn, job_id, stage, status):
    with transaction(conn):
        row = conn.execute("SELECT stages_json FROM jobs WHERE job_id = %s", (job_id,)).fetchone()
        if not row:
            return
        stages = row["stages_json"]
        if isinstance(stages, str):
            stages = json.loads(stages)
        stages[stage]["status"] = status
        if status == "done" and stages[stage]["total"] == 0:
            stages[stage]["total"] = stages[stage]["done"]
        conn.execute(
            "UPDATE jobs SET stages_json = %s, stage = %s, heartbeat_at = now() WHERE job_id = %s",
            (json.dumps(stages), stage, job_id),
        )


def progress(conn, job_id, stage, done, total=None):
    with transaction(conn):
        row = conn.execute("SELECT stages_json FROM jobs WHERE job_id = %s", (job_id,)).fetchone()
        if not row:
            return
        stages = row["stages_json"]
        if isinstance(stages, str):
            stages = json.loads(stages)
        st = stages[stage]
        st["done"] = int(done)
        if total is not None:
            st["total"] = int(total)
        conn.execute(
            "UPDATE jobs SET stages_json = %s, stage = %s, done = %s, total = %s, heartbeat_at = now() WHERE job_id = %s",
            (json.dumps(stages), stage, st["done"], st["total"], job_id),
        )


def reporter(conn, job_id, stage, min_interval=0.5):
    """Throttled progress callback: report(done, total=None)."""
    last = [0.0]

    def report(done, total=None):
        now = time.monotonic()
        finished = total is not None and done >= total
        if finished or now - last[0] >= min_interval:
            last[0] = now
            progress(conn, job_id, stage, done, total)

    return report


def finish(conn, job_id):
    conn.execute(
        "UPDATE jobs SET status = 'done', finished_at = now(), heartbeat_at = now() WHERE job_id = %s",
        (job_id,),
    )


def fail(conn, job_id, error):
    conn.execute(
        "UPDATE jobs SET status = 'failed', error = %s, finished_at = now(), heartbeat_at = now() WHERE job_id = %s",
        (str(error)[:2000], job_id),
    )


def requeue_stale(conn, stale_s):
    """Running jobs with an old heartbeat (crashed worker) go back to the queue."""
    cur = conn.execute(
        "UPDATE jobs SET status = 'queued' WHERE status = 'running' AND heartbeat_at < now() - make_interval(secs => %s)",
        (float(stale_s),),
    )
    return cur.rowcount


def fraction(job):
    stages = job.get("stages") or {}
    if not stages:
        return 0.0
    total = 0.0
    for st in stages.values():
        if st["status"] == "done":
            total += 1.0
        elif st["status"] == "running" and st["total"] > 0:
            total += min(st["done"] / st["total"], 1.0)
    return round(total / len(stages), 3)


def to_public(job):
    return {
        "job_id": job["job_id"],
        "appid": job["appid"],
        "game": job["game"],
        "status": job["status"],
        "stage": job["stage"],
        "progress": fraction(job),
        "stages": job["stages"],
        "error": job["error"],
        "created_at": _iso(job["created_at"]),
        "finished_at": _iso(job["finished_at"]),
    }
