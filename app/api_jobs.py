"""GET /api/jobs/<id> and GET /api/games/<appid>/job (polled by the frontend)."""
from flask import Blueprint, jsonify

from app.blueprints import get_db
from patchdiff.jobs import queue

bp = Blueprint("jobs", __name__)


@bp.get("/api/jobs/<job_id>")
def job_status(job_id):
    with get_db() as conn:
        job = queue.get_job(conn, job_id)
        return (jsonify(queue.to_public(job)), 200) if job else (jsonify(error="job not found"), 404)


@bp.get("/api/games/<appid>/job")
def latest_job(appid):
    with get_db() as conn:
        job = queue.latest_job_for_appid(conn, appid)
        return (jsonify(queue.to_public(job)), 200) if job else (jsonify(error="no job for this game"), 404)
