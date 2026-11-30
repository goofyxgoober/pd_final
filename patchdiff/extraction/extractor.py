"""Batched LLM extraction over pending `change` records, followed by deterministic validation.

Failure handling:
  - If an LLM call fails or returns nothing usable, the batch is left at extracted=0 so the next run retries it.
  - Rows missing from an otherwise good response are retried once, then marked flags='llm_error'.
  - After MAX_CONSECUTIVE_FAILURES failed batches in a row the stage raises, so the job shows the real error.
  - If too many rows end up failed or skipped (EXTRACT_MAX_ERROR_RATE, default 0.5) the stage raises at the end.
"""
import os

from patchdiff import config
from patchdiff.extraction.schema import EXTRACTION_SCHEMA, SYSTEM, build_prompt
from patchdiff.extraction.validators import canon, validate

UPDATE_SQL = ("UPDATE records SET item=?, item_canon=?, stat=?, change_type=?, old_value=?, new_value=?, "
              "validated=?, flags=?, extracted=1 WHERE record_id=?")

MAX_CONSECUTIVE_FAILURES = 3
MAX_ERROR_RATE = float(os.environ.get("EXTRACT_MAX_ERROR_RATE", "0.5"))


def _outputs(res):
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
            out[int(r["idx"])] = r
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _call(llm, texts):
    return _outputs(llm.json_chat(SYSTEM, build_prompt(texts), EXTRACTION_SCHEMA, name="extraction"))


def extract_pending(conn, llm, appid=None, batch_size=None, report=None, limit=None):
    batch_size = batch_size or config.LLM_BATCH_SIZE
    sql = "SELECT record_id, full_text, text FROM records WHERE extracted=0 AND (seg_label IS NULL OR seg_label='change')"
    args = []
    if appid is not None:
        sql += " AND appid=?"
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
    last_error = None

    for i in range(0, total, batch_size):
        batch = rows[i:i + batch_size]
        texts = [r["full_text"] or r["text"] for r in batch]

        try:
            outs = _call(llm, texts)
            if not outs:
                raise ValueError("response had no usable records")
            failures = 0
        except Exception as e:  # noqa: BLE001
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
                for k, j in enumerate(missing):
                    if k in retry:
                        outs[j] = retry[k]
            except Exception as e:  # noqa: BLE001
                last_error = e

        conn.execute("BEGIN IMMEDIATE")
        try:
            for j, r in enumerate(batch):
                out = outs.get(j)
                if out is None:   # model answered but never covered this row; mark so it doesn't loop forever
                    conn.execute(UPDATE_SQL, ("", "", "", "other", "", "", 0, "llm_error", r["record_id"]))
                    errored += 1
                    continue
                fields, flags = validate(texts[j], out)
                conn.execute(UPDATE_SQL, (fields["item"], canon(fields["item"]), fields["stat"],
                                          fields["change_type"], fields["old_value"], fields["new_value"],
                                          fields["validated"], ",".join(flags), r["record_id"]))
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        if report:
            report(min(i + batch_size, total), total)

    bad = skipped + errored
    if total and bad / total > MAX_ERROR_RATE:
        raise RuntimeError(f"extraction failed for {bad}/{total} records (last error: {last_error})")
    return total