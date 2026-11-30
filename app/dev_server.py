"""Standalone dev server for v2 (does not need the original app/server.py).

  python -m app.dev_server --port 5000

Search needs patchdiff/bm25.py and patchdiff/preprocess.py from the original project (see README_V2).
"""
import argparse

from flask import Flask, jsonify, render_template, request

from app.blueprints import register
from patchdiff import config
from patchdiff.db import connect

EXPANSIONS = {
    "nerf": ["reduced", "decreased", "lowered"], "buff": ["increased", "improved", "raised"],
    "cd": ["cooldown"], "dmg": ["damage"], "hp": ["health"], "ms": ["movement", "speed"],
}


def expand(query):
    extra = [s for w in query.lower().split() for s in EXPANSIONS.get(w, [])]
    return " ".join([query, *extra])


def create_app(dsn=None):
    app = Flask(__name__)
    register(app, dsn)
    state = {}

    def manager():
        if "mgr" not in state:
            from patchdiff.embeddings.embedder import Embedder   # lazy: the model loads on first query
            from patchdiff.search.index_manager import IndexManager
            conn_str = app.config.get("DATABASE_URL")
            state["mgr"] = IndexManager(lambda: connect(conn_str, prepare_threshold=None), Embedder())
        return state["mgr"]

    @app.get("/")
    def index():
        return render_template("dev_index.html")

    @app.get("/api/search")
    def search():
        q = request.args.get("q", "").strip()
        if not q:
            return jsonify(results=[], total=0)
        mode = request.args.get("mode", "hybrid")
        if mode not in ("hybrid", "bm25", "dense"):
            return jsonify(error="mode must be hybrid, bm25 or dense"), 400
        try:
            k = max(1, min(int(request.args.get("k", 10)), 50))
        except ValueError:
            return jsonify(error="k must be an integer"), 400
        mgr = manager()
        try:
            mgr.maybe_reload()
        except ImportError as e:
            return jsonify(error=f"Missing original module: {e}. Copy bm25.py and preprocess.py from the original repo."), 501
        if not mgr.records:
            return jsonify(results=[], total=0, note="No indexed records yet. Add a game and let the worker finish.")
        game, ctype = request.args.get("game", ""), request.args.get("type", "")
        allow = [(not game or r["appid"] == game) and (not ctype or r["change_type"] == ctype) for r in mgr.records]
        hits = mgr.searcher.search(q, expand(q), k=k, allow=allow, mode=mode)
        cols = ("record_id", "game", "date", "version", "section", "parent", "text", "item", "stat",
                "change_type", "old_value", "new_value", "validated", "flags", "url")
        results = [
            {
                **{c: (str(mgr.records[i][c]) if c == "date" and mgr.records[i][c] is not None else mgr.records[i][c]) for c in cols},
                "score": round(s, 5),
            }
            for i, s in hits
        ]
        return jsonify(results=results, total=len(results), mode=mode)

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--dsn", "--db", dest="dsn", default=config.DATABASE_URL)
    a = ap.parse_args()
    create_app(a.dsn).run(port=a.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
