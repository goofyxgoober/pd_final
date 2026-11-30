"""GET /api/jobs/<id> and GET /api/games/<appid>/job  (polled by the frontend)."""
from flask import Blueprint, current_app, jsonify

from patchdiff.db import connect
from patchdiff.jobs import queue

bp = Blueprint("jobs", __name__)


def _conn():
    return connect(current_app.config.get("PATCHDIFF_DB"))


@bp.get("/api/jobs/<job_id>")
def job_status(job_id):
    conn = _conn()
    try:
        job = queue.get_job(conn, job_id)
        return (jsonify(queue.to_public(job)), 200) if job else (jsonify(error="job not found"), 404)
    finally:
        conn.close()


@bp.get("/api/games/<appid>/job")
def latest_job(appid):
    conn = _conn()
    try:
        job = queue.latest_job_for_appid(conn, appid)
        return (jsonify(queue.to_public(job)), 200) if job else (jsonify(error="no job for this game"), 404)
    finally:
        conn.close()
