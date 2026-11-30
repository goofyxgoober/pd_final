"""POST /api/games (submit an appid) and GET /api/games (tracked games + status)."""
from flask import Blueprint, jsonify, request

from app.blueprints import get_db
from patchdiff.embeddings.store import SEARCHABLE
from patchdiff.jobs import queue, steam
from patchdiff.jobs.limits import Rejected, check_submission, validate_appid

bp = Blueprint("games", __name__)


def _client_ip():
    # Behind a proxy, configure ProxyFix at deploy time instead of trusting this header blindly.
    fwd = request.headers.get("X-Forwarded-For", "")
    return (fwd.split(",")[0].strip() or request.remote_addr or "")


def _format_game(r):
    d = dict(r)
    if hasattr(d.get("last_synced_at"), "isoformat"):
        d["last_synced_at"] = d["last_synced_at"].isoformat()
    return d


@bp.post("/api/games")
def add_game():
    body = request.get_json(silent=True) or {}
    try:
        appid = validate_appid(body.get("appid"))
    except Rejected as e:
        return jsonify(error=e.message), e.status

    with get_db() as conn:
        existing = queue.active_job_for_appid(conn, appid)
        if existing:  # everyone watching the same game shares one job
            return jsonify(job=queue.to_public(existing), reused=True), 200
        try:
            check_submission(conn, _client_ip())
        except Rejected as e:
            return jsonify(error=e.message), e.status
        try:
            info = steam.probe(appid)
        except steam.SteamError:
            return jsonify(error="Could not reach Steam. Try again shortly."), 502
        if not info["has_news"]:
            return jsonify(error="No announcements found for that app id."), 404

        conn.execute(
            "INSERT INTO games(appid, name, slug, status) VALUES (%s, %s, %s, 'pending') "
            "ON CONFLICT(appid) DO UPDATE SET name = EXCLUDED.name",
            (appid, info["name"], steam.slugify(info["name"])),
        )
        job_id = queue.create_job(conn, appid, game=info["name"], client_ip=_client_ip())
        return jsonify(job=queue.to_public(queue.get_job(conn, job_id)), reused=False), 202


@bp.get("/api/games")
def list_games():
    with get_db() as conn:
        rows = conn.execute(
            f"SELECT g.appid, g.name, g.status, g.last_synced_at, g.last_job_id, "
            f"(SELECT COUNT(*) FROM records WHERE appid = g.appid AND {SEARCHABLE}) AS records "
            f"FROM games g ORDER BY g.name"
        ).fetchall()
        return jsonify(games=[_format_game(r) for r in rows])
