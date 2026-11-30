"""SQLite-backed job queue. A job = one game (appid). Stages are idempotent, so jobs are resumable."""
import json
import time
import uuid
from datetime import UTC, datetime, timedelta

from patchdiff.db import transaction

STAGES = ["scrape", "segment", "classify", "extract", "embed", "index"]
ACTIVE = ("queued", "running")


def _now(offset_s=0):
    return (datetime.now(UTC) + timedelta(seconds=offset_s)).isoformat(timespec="seconds")


def _blank_stages():
    return {s: {"status": "pending", "done": 0, "total": 0} for s in STAGES}


def _row(row):
    if row is None:
        return None
    d = dict(row)
    d["stages"] = json.loads(d.pop("stages_json") or "{}")
    d["params"] = json.loads(d.pop("params_json") or "{}")
    return d


def create_job(conn, appid, game="", client_ip="", params=None):
    job_id = uuid.uuid4().hex[:12]
    now = _now()
    conn.execute(
        "INSERT INTO jobs(job_id, appid, game, status, stages_json, params_json, client_ip, created_at, heartbeat_at)"
        " VALUES (?,?,?,?,?,?,?,?,?)",
        (job_id, str(appid), game, "queued", json.dumps(_blank_stages()),
         json.dumps(params or {}), client_ip, now, now),
    )
    return job_id


def get_job(conn, job_id):
    return _row(conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone())


def latest_job_for_appid(conn, appid):
    return _row(conn.execute(
        "SELECT * FROM jobs WHERE appid=? ORDER BY created_at DESC, rowid DESC LIMIT 1", (str(appid),)).fetchone())


def active_job_for_appid(conn, appid):
    return _row(conn.execute(
        "SELECT * FROM jobs WHERE appid=? AND status IN ('queued','running') ORDER BY created_at LIMIT 1",
        (str(appid),)).fetchone())


def queue_depth(conn):
    return conn.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]


def recent_submissions(conn, ip, window_s=3600):
    return conn.execute(
        "SELECT COUNT(*) FROM jobs WHERE client_ip=? AND created_at>=?", (ip, _now(-window_s))).fetchone()[0]


def claim_next(conn):
    """Atomically move the oldest queued job to running and return it (None if empty)."""
    with transaction(conn):
        row = conn.execute("SELECT job_id FROM jobs WHERE status='queued' ORDER BY created_at, rowid LIMIT 1").fetchone()
        if row is None:
            return None
        now = _now()
        conn.execute(
            "UPDATE jobs SET status='running', started_at=COALESCE(started_at, ?), heartbeat_at=? "
            "WHERE job_id=? AND status='queued'", (now, now, row["job_id"]))
    return get_job(conn, row["job_id"])


def set_stage(conn, job_id, stage, status):
    with transaction(conn):
        row = conn.execute("SELECT stages_json FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        stages = json.loads(row["stages_json"])
        stages[stage]["status"] = status
        if status == "done" and stages[stage]["total"] == 0:
            stages[stage]["total"] = stages[stage]["done"]
        conn.execute("UPDATE jobs SET stages_json=?, stage=?, heartbeat_at=? WHERE job_id=?",
                     (json.dumps(stages), stage, _now(), job_id))


def progress(conn, job_id, stage, done, total=None):
    with transaction(conn):
        row = conn.execute("SELECT stages_json FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        stages = json.loads(row["stages_json"])
        st = stages[stage]
        st["done"] = int(done)
        if total is not None:
            st["total"] = int(total)
        conn.execute("UPDATE jobs SET stages_json=?, stage=?, done=?, total=?, heartbeat_at=? WHERE job_id=?",
                     (json.dumps(stages), stage, st["done"], st["total"], _now(), job_id))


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
    conn.execute("UPDATE jobs SET status='done', finished_at=?, heartbeat_at=? WHERE job_id=?",
                 (_now(), _now(), job_id))


def fail(conn, job_id, error):
    conn.execute("UPDATE jobs SET status='failed', error=?, finished_at=?, heartbeat_at=? WHERE job_id=?",
                 (str(error)[:2000], _now(), _now(), job_id))


def requeue_stale(conn, stale_s):
    """Running jobs with an old heartbeat (crashed worker) go back to the queue."""
    cur = conn.execute("UPDATE jobs SET status='queued' WHERE status='running' AND heartbeat_at<?",
                       (_now(-stale_s),))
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
        "job_id": job["job_id"], "appid": job["appid"], "game": job["game"],
        "status": job["status"], "stage": job["stage"], "progress": fraction(job),
        "stages": job["stages"], "error": job["error"],
        "created_at": job["created_at"], "finished_at": job["finished_at"],
    }
