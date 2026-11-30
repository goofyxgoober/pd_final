"""Run the ingestion worker: python scripts/run_worker.py [--once]"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from patchdiff.jobs.worker import main

if __name__ == "__main__":
    main()
