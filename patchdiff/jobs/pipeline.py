"""Per-game pipeline: scrape -> segment -> classify -> extract -> embed -> index.

Every stage is idempotent (only touches unprocessed rows), so a crashed job can simply be re-run.
"""
import logging
import traceback
from datetime import UTC, datetime

from patchdiff import config
from patchdiff.classifiers import cascade
from patchdiff.classifiers.segment_clf import HeuristicClassifier, SegmentClassifier
from patchdiff.db import bump_index_version, transaction
from patchdiff.distill.dataset import iter_posts
from patchdiff.embeddings import store
from patchdiff.extraction.extractor import extract_pending
from patchdiff.jobs import queue, steam
from patchdiff.segmenter import INSERT_SQL, Segment, build_record_rows

log = logging.getLogger(__name__)


class Context:
    """Lazily-built heavy objects, created once per worker process."""

    def __init__(self, conn):
        self.conn = conn
        self._embedder = self._llm = self._clf = None

    @property
    def embedder(self):
        if self._embedder is None:
            from patchdiff.embeddings.embedder import Embedder
            self._embedder = Embedder()
        return self._embedder

    @property
    def llm(self):
        if self._llm is None:
            from patchdiff.extraction.llm_client import LocalLLM
            self._llm = LocalLLM()
        return self._llm

    @property
    def clf(self):
        if self._clf is None:
            if config.SEGMENT_MODEL_PATH.exists():
                self._clf = SegmentClassifier.load(config.SEGMENT_MODEL_PATH)
            else:
                log.warning("No trained segment model at %s; using heuristic bootstrap.", config.SEGMENT_MODEL_PATH)
                self._clf = HeuristicClassifier()
        return self._clf


def _game(ctx, job):
    row = ctx.conn.execute("SELECT * FROM games WHERE appid = %s", (job["appid"],)).fetchone()
    return (row["name"] if row else job["game"]) or f"app-{job['appid']}"


def stage_scrape(ctx, job, report):
    name = _game(ctx, job)
    steam.scrape_incremental(job["appid"], name, config.DATA_DIR, config.MAX_POSTS_PER_GAME, progress=report)


def stage_segment(ctx, job, report):
    conn, appid, name = ctx.conn, job["appid"], _game(ctx, job)
    gdir = steam.game_dir(config.DATA_DIR, appid, name)
    known = {r["gid"] for r in conn.execute("SELECT DISTINCT gid FROM records WHERE appid = %s", (appid,))}
    todo = [p for g, p in iter_posts(gdir.parent) if g == gdir.name and str(p["gid"]) not in known]
    slug = steam.slugify(name)
    for i, post in enumerate(todo, 1):
        rows = build_record_rows(post, appid, slug)
        with transaction(conn):
            conn.executemany(INSERT_SQL, rows)
        report(i, len(todo))
    if not todo:
        report(0, 0)


def stage_classify(ctx, job, report):
    conn, appid = ctx.conn, job["appid"]
    gids = [r["gid"] for r in conn.execute("SELECT DISTINCT gid FROM records WHERE appid = %s AND seg_label IS NULL", (appid,))]
    fallback = cascade.llm_fallback(ctx.llm) if config.CASCADE_LLM else None
    log_path = config.LABELS_DIR / "uncertain.jsonl"
    config.LABELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as ulog:
        for i, gid in enumerate(gids, 1):
            rows = conn.execute("SELECT record_id, section, depth, parent, text, seg_idx, seg_pos FROM records "
                                "WHERE gid = %s AND appid = %s ORDER BY seg_idx", (gid, appid)).fetchall()
            segs = [Segment(r["seg_idx"], r["section"] or "", r["depth"] or 0, r["parent"] or "", r["text"], r["seg_pos"] or 0.0)
                    for r in rows]
            results = cascade.classify_segments(segs, ctx.clf, ctx.embedder, fallback=fallback, uncertain_log=ulog)
            with transaction(conn):
                conn.executemany("UPDATE records SET seg_label = %s, seg_score = %s, seg_source = %s WHERE record_id = %s",
                                 [(lab, sc, src, r["record_id"]) for r, (lab, sc, src) in zip(rows, results)])
            report(i, len(gids))
    if not gids:
        report(0, 0)


def stage_extract(ctx, job, report):
    extract_pending(ctx.conn, ctx.llm, appid=job["appid"], report=report)


def stage_embed(ctx, job, report):
    store.embed_pending(ctx.conn, ctx.embedder, appid=job["appid"], report=report)


def stage_index(ctx, job, report):
    bump_index_version(ctx.conn)
    report(1, 1)


STAGE_FUNCS = [("scrape", stage_scrape), ("segment", stage_segment), ("classify", stage_classify),
               ("extract", stage_extract), ("embed", stage_embed), ("index", stage_index)]


def _set_game(conn, appid, status, job_id=None, synced=False):
    if synced:
        conn.execute(
            "UPDATE games SET status = %s, last_job_id = COALESCE(%s, last_job_id), last_synced_at = now() WHERE appid = %s",
            (status, job_id, appid),
        )
    else:
        conn.execute(
            "UPDATE games SET status = %s, last_job_id = COALESCE(%s, last_job_id) WHERE appid = %s",
            (status, job_id, appid),
        )


def run_job(ctx, job):
    conn, jid = ctx.conn, job["job_id"]
    stage = "scrape"
    _set_game(conn, job["appid"], "ingesting", jid)
    try:
        for stage, fn in STAGE_FUNCS:
            queue.set_stage(conn, jid, stage, "running")
            fn(ctx, job, queue.reporter(conn, jid, stage))
            queue.set_stage(conn, jid, stage, "done")
        queue.finish(conn, jid)
        _set_game(conn, job["appid"], "ready", jid, synced=True)
    except Exception as e:  # noqa: BLE001 - any stage failure marks the job failed
        log.error("job %s failed in %s\n%s", jid, stage, traceback.format_exc())
        queue.fail(conn, jid, f"{stage}: {e}")
        _set_game(conn, job["appid"], "failed", jid)
