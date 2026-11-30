"""Apply migrations to initialize/upgrade schema: python scripts/init_db.py [--dsn <url>]"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from patchdiff import config
from patchdiff.db import connect, migrate

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", default=config.DATABASE_URL)
    args = ap.parse_args()
    migrate(connect(args.dsn)).close()
    print("Database migrations applied successfully.")
