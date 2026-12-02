"""Batched LLM extraction over pending `change` records, followed by deterministic validation.

A bullet may yield several records (one per item). The first item updates the original
row (record_id unchanged, sub_idx 0); additional items become sibling rows with
deterministic ids and parent_record_id pointing at the original.

Failure handling:
  - If an LLM call fails or returns nothing usable, the batch is left at extracted=0 so the next run retries it.
  - Rows missing from an otherwise good response are retried once, then marked flags='llm_error'.
  - After MAX_CONSECUTIVE_FAILURES failed batches in a row the stage raises, so the job shows the real error.
  - If too many rows end up failed or skipped (EXTRACT_MAX_ERROR_RATE, default 0.5) the stage raises at the end.
"""
import hashlib
import logging
import os

from patchdiff import config
from patchdiff.db import transaction
from patchdiff.extraction.schema import EXTRACTION_SCHEMA, SYSTEM, build_prompt
from patchdiff.extraction.validators import canon, validate

log = logging.getLogger(__name__)

UPDATE_SQL = ("UPDATE records SET item = %s, item_canon = %s, stat = %s, change_type = %s, old_value = %s, new_value = %s, "
              "validated = %s, flags = %s, extracted = true WHERE record_id = %s")

# Sibling row: copy the parent's bullet-level columns, set the extracted fields.
CHILD_SQL = (
    "INSERT INTO records(record_id, appid, game, gid, url, date, post_title, version, section, parent, text, full_text, "
    "seg_idx, seg_pos, depth, seg_label, seg_score, seg_source, parent_record_id, sub_idx, "
    "item, item_canon, stat, change_type, old_value, new_value, validated, flags, extracted) "
    "SELECT %s, appid, game, gid, url, date, post_title, version, section, parent, text, full_text, "
    "seg_idx, seg_pos, depth, seg_label, seg_score, seg_source, %s, %s, "
    "%s, %s, %s, %s, %s, %s, %s, %s, true "
    "FROM records WHERE record_id = %s "
    "ON CONFLICT (record_id) DO NOTHING"
)

MAX_CONSECUTIVE_FAILURES = 3
MAX_ERROR_RATE = float(os.environ.get("EXTRACT_MAX_ERROR_RATE", "0.5"))
MAX_ITEMS_PER_BULLET = 20  # a hallucinated list can't explode the table


def _outputs(res):
    """{idx: [record, ...]} - several records may share an idx (one per item)."""
    if isinstance(res, dict):
        recs = res.get("records", [])
    elif isinstance(res, list):
        recs = res
    else:
        recs = []
    if not isinstance(recs, list):
        recs = []
    out = {}
    for r in recs:  # parse per item so one bad entry doesn't discard the batch
        if not isinstance(r, dict):
            continue
        try:
            idx = int(r["idx"])
        except (KeyError, TypeError, ValueError):
            continue
        out.setdefault(idx, []).append(r)
    return out


def _call(llm, texts):
    return _outputs(llm.json_chat(SYSTEM, build_prompt(texts), EXTRACTION_SCHEMA, name="extraction"))


def child_id(parent_id, fields):
    key = "|".join((parent_id, canon(fields["item"]), fields["stat"].lower(),
                    fields["old_value"], fields["new_value"]))
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def _write_row(conn, rid, text, raw):
    """Validate every extracted item for one bullet and persist them. Call inside a transaction."""
    results, seen = [], set()
    for out in raw:
        fields, flags = validate(text, out)
        key = (canon(fields["item"]), fields["stat"].lower(), fields["old_value"], fields["new_value"])
        if key in seen:
            continue
        seen.add(key)
        results.append((fields, flags))

    valid = [(f, fl) for f, fl in results if "item_not_in_text" not in fl]
    if valid:
        dropped = len(results) - len(valid)
        if dropped:
            log.debug("dropped item_not_in_text for %s: dropped=%s kept=%s",
                      rid, [f["item"] for f, fl in results if "item_not_in_text" in fl],
                      [f["item"] for f, _ in valid])
        results = valid[:MAX_ITEMS_PER_BULLET]
    elif results:
        dropped = len(results) - 1
        if dropped:
            log.debug("dropped all-invalid extras for %s: dropped=%s kept=%s",
                      rid, [f["item"] for f, _ in results[1:]], [results[0][0]["item"]])
        results = results[:1]
    else:
        dropped = 0

    # Re-extraction starts clean: drop siblings from any earlier attempt.
    conn.execute("DELETE FROM embeddings WHERE record_id IN "
                 "(SELECT record_id FROM records WHERE parent_record_id = %s)", (rid,))
    conn.execute("DELETE FROM records WHERE parent_record_id = %s", (rid,))

    multi = len(results) > 1
    for n, (fields, flags) in enumerate(results):
        fl = flags + (["multi_item"] if multi else [])
        vals = (fields["item"], canon(fields["item"]), fields["stat"], fields["change_type"],
                fields["old_value"], fields["new_value"], bool(fields["validated"]), ",".join(fl))
        if n == 0:
            conn.execute(UPDATE_SQL, vals + (rid,))
        else:
            conn.execute(CHILD_SQL, (child_id(rid, fields), rid, n) + vals + (rid,))
    return len(results), dropped


def extract_pending(conn, llm, appid=None, batch_size=None, report=None, limit=None):
    batch_size = batch_size or config.LLM_BATCH_SIZE
    sql = "SELECT record_id, full_text, text FROM records WHERE extracted = false AND (seg_label IS NULL OR seg_label = 'change')"
    args = []
    if appid is not None:
        sql += " AND appid = %s"
        args.append(str(appid))
    if limit:
        sql += f" LIMIT {int(limit)}"
    rows = conn.execute(sql, args).fetchall()
    total = len(rows)
    if report:
        report(0, total)

    failures = 0      # consecutive failed batches
    skipped = 0       # rows left at extracted=0 because their batch failed
    errored = 0       # rows marked llm_error
    dropped_total = 0
    last_error = None

    for i in range(0, total, batch_size):
        batch = rows[i:i + batch_size]
        texts = [r["full_text"] or r["text"] for r in batch]

        try:
            outs = _call(llm, texts)
            log.debug("extract batch %d..%d expected idx=0..%d returned idx=%s",
                      i, i + len(batch) - 1, len(batch) - 1, sorted(outs))
            if not outs:
                raise ValueError("response had no usable records")
            failures = 0
        except Exception as e:
            failures += 1
            skipped += len(batch)
            last_error = e
            if failures >= MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError(f"extraction stopped after {failures} failed batches in a row: {last_error}") from e
            if report:
                report(min(i + batch_size, total), total)
            continue

        # Good response that skipped some rows: retry just those once.
        missing = [j for j in range(len(batch)) if j not in outs]
        if missing:
            try:
                retry = _call(llm, [texts[j] for j in missing])
                log.debug("extract retry missing=%s expected idx=0..%d returned idx=%s",
                          missing, len(missing) - 1, sorted(retry))
                for k, j in enumerate(missing):
                    if k in retry:
                        outs[j] = retry[k]
            except Exception as e:  # noqa: BLE001
                last_error = e

        with transaction(conn):
            for j, r in enumerate(batch):
                raw = outs.get(j)
                if not raw:   # model answered but never covered this row; mark so it doesn't loop forever
                    conn.execute(UPDATE_SQL, ("", "", "", "other", "", "", False, "llm_error", r["record_id"]))
                    errored += 1
                    continue
                _, dropped = _write_row(conn, r["record_id"], texts[j], raw)
                dropped_total += dropped
        if report:
            report(min(i + batch_size, total), total)

    log.info("extraction finished: %d bullet(s) processed, %d item_not_in_text item(s) dropped",
             total, dropped_total)
    bad = skipped + errored
    if total and bad / total > MAX_ERROR_RATE:
        raise RuntimeError(f"extraction failed for {bad}/{total} records (last error: {last_error})")
    return total
