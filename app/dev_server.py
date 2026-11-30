"""Standalone dev server for v2 (does not need the original app/server.py).

  python -m app.dev_server --port 5000

Search needs patchdiff/bm25.py and patchdiff/preprocess.py from the original project (see README_V2).
"""
import argparse

from flask import Flask, jsonify, render_template, request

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


def create_app(dsn=None):
    app = Flask(__name__)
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
        return render_template(
            "dev_index.html",
            search_backend=app.config.get("SEARCH_BACKEND", config.SEARCH_BACKEND),
            search_api_url=app.config.get("SEARCH_API_URL", config.SEARCH_API_URL),
        )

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
            return jsonify(error=f"Missing original module: {e}. Copy bm25.py and preprocess.py from the original repo."), 501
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
