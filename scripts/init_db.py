"""Create/upgrade the SQLite schema: python scripts/init_db.py"""
from patchdiff.db import connect, migrate

if __name__ == "__main__":
    migrate(connect()).close()
    print("database ready")
