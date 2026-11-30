"""One-line integration point: `from app.blueprints import register; register(app)` in app/server.py."""
from patchdiff import config
from patchdiff.db import connect, migrate


def register(app, db_path=None):
    app.config.setdefault("PATCHDIFF_DB", db_path or config.DB_PATH)
    migrate(connect(app.config["PATCHDIFF_DB"])).close()
    from app.api_games import bp as games_bp
    from app.api_jobs import bp as jobs_bp
    app.register_blueprint(games_bp)
    app.register_blueprint(jobs_bp)
