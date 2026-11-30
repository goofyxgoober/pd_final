"""Background worker process.

  python scripts/run_worker.py            # run forever
  python scripts/run_worker.py --once     # drain the queue, then exit
"""
import argparse
import logging
import time

from patchdiff import config
from patchdiff.db import connect, migrate
from patchdiff.jobs import pipeline, queue

log = logging.getLogger("worker")


def run(dsn=None, once=False, poll=2.0):
    conn = migrate(connect(dsn or config.DATABASE_URL))
    ctx = pipeline.Context(conn)
    while True:
        n = queue.requeue_stale(conn, config.STALE_HEARTBEAT_SECONDS)
        if n:
            log.warning("requeued %d stale job(s)", n)
        job = queue.claim_next(conn)
        if job is None:
            if once:
                return
            time.sleep(poll)
            continue
        log.info("running job %s (appid %s)", job["job_id"], job["appid"])
        pipeline.run_job(ctx, job)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", "--db", dest="dsn", default=config.DATABASE_URL)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    run(a.dsn, once=a.once)


if __name__ == "__main__":
    main()
