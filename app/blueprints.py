"""One-line integration point: `from app.blueprints import register; register(app)` in app/server.py."""
import atexit
from contextlib import contextmanager
from flask import current_app

from patchdiff import config
from patchdiff.db import connect, get_pool, migrate


@contextmanager
def get_db():
    """Acquire a pooled connection if DB_POOL is configured, otherwise create a single connection."""
    pool = current_app.config.get("DB_POOL")
    if pool is not None:
        with pool.connection() as conn:
            yield conn
    else:
        conn = connect(current_app.config.get("DATABASE_URL"), prepare_threshold=None)
        try:
            yield conn
        finally:
            conn.close()


def register(app, dsn=None):
    db_url = dsn or config.DATABASE_URL
    app.config.setdefault("DATABASE_URL", db_url)
    app.config.setdefault("PATCHDIFF_DB", db_url)
    if db_url and "DB_POOL" not in app.config:
        try:
            pool = get_pool(db_url, prepare_threshold=None)
            app.config["DB_POOL"] = pool
            atexit.register(pool.close)
            with pool.connection() as conn:
                migrate(conn)
        except Exception:
            # When DATABASE_URL is not yet configured or during test setup
            pass
    from app.api_games import bp as games_bp
    from app.api_jobs import bp as jobs_bp
    app.register_blueprint(games_bp)
    app.register_blueprint(jobs_bp)
