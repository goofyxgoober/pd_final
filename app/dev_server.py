"""Standalone dev server for v2 (does not need the original app/server.py).

  python -m app.dev_server --port 5000

Search needs patchdiff/bm25.py and patchdiff/preprocess.py from the original project (see README_V2).
"""
import argparse
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from app.blueprints import register
from patchdiff import config
from patchdiff.db import connect
from patchdiff.search.service import (
    SearchState,
    ValidationError,
    assert_model_matches,
)
from patchdiff.search.service import (
    search as service_search,
)
from patchdiff.search.timeline_stats import (
    TimelineStatsValidationError,
    get_record,
    get_stats,
    get_timeline,
    validate_record_params,
    validate_timeline_params,
)


def create_app(dsn=None):
    root_dir = Path(__file__).resolve().parent.parent
    public_dir = root_dir / "public"
    app_static_dir = Path(__file__).resolve().parent / "static"

    app = Flask(__name__, static_folder=str(public_dir), static_url_path="")
    register(app, dsn)
    state = {}

    def get_search_state(conn):
        if "state" not in state:
            from patchdiff.embeddings.embedder import Embedder

            embedder = Embedder()
            assert_model_matches(conn, embedder)
            state["state"] = SearchState(embedder)
        return state["state"]

    @app.get("/")
    def index():
        return send_from_directory(str(public_dir), "index.html")

    @app.get("/evals")
    def evals():
        return send_from_directory(str(public_dir), "evals.html")

    @app.get("/static/<path:filename>")
    def dev_static(filename):
        return send_from_directory(str(app_static_dir), filename)

    @app.get("/api/search")
    def search():
        conn_str = app.config.get("DATABASE_URL")
        conn = connect(conn_str, prepare_threshold=None)
        try:
            st = get_search_state(conn)
            res = service_search(request.args.to_dict(), conn, st)
            return jsonify(res)
        except ValidationError as e:
            return jsonify(error=e.message), e.status_code
        except ImportError as e:
            return (
                jsonify(
                    error=f"Missing original module: {e}. Copy bm25.py and preprocess.py from the original repo."
                ),
                501,
            )
        finally:
            conn.close()

    @app.get("/api/timeline")
    def timeline():
        conn_str = app.config.get("DATABASE_URL")
        conn = connect(conn_str, prepare_threshold=None)
        try:
            validated = validate_timeline_params(request.args.to_dict())
            res = get_timeline(conn, validated["item"], validated["game"])
            return jsonify(res)
        except TimelineStatsValidationError as e:
            return jsonify(error=e.message), e.status_code
        finally:
            conn.close()

    @app.get("/api/stats")
    def stats():
        conn_str = app.config.get("DATABASE_URL")
        conn = connect(conn_str, prepare_threshold=None)
        try:
            res = get_stats(conn)
            return jsonify(res)
        finally:
            conn.close()

    @app.get("/api/record")
    def record():
        conn_str = app.config.get("DATABASE_URL")
        conn = connect(conn_str, prepare_threshold=None)
        try:
            validated = validate_record_params(request.args.to_dict())
            res = get_record(conn, validated["id"])
            if res is None:
                return jsonify(error="Record not found"), 404
            return jsonify(res)
        except TimelineStatsValidationError as e:
            return jsonify(error=e.message), e.status_code
        finally:
            conn.close()

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--dsn", "--db", dest="dsn", default=config.DATABASE_URL)
    a = ap.parse_args()
    create_app(a.dsn).run(port=a.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
