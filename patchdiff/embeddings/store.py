"""Persist/load record embeddings (float32 blobs) in SQLite, keyed by (record_id, model)."""
import numpy as np

from patchdiff.embeddings.embedder import record_embed_text

SEARCHABLE = "extracted=1 AND (seg_label IS NULL OR seg_label='change')"


def pending(conn, model, appid=None):
    sql = ("SELECT r.* FROM records r LEFT JOIN embeddings e ON e.record_id=r.record_id AND e.model=? "
           "WHERE e.record_id IS NULL AND r.extracted=1 AND (r.seg_label IS NULL OR r.seg_label='change')")
    args = [model]
    if appid is not None:
        sql += " AND r.appid=?"
        args.append(str(appid))
    return conn.execute(sql, args).fetchall()


def embed_pending(conn, embedder, appid=None, chunk=256, report=None):
    rows = pending(conn, embedder.model_name, appid)
    total = len(rows)
    for i in range(0, total, chunk):
        part = rows[i:i + chunk]
        mat = embedder.embed_docs([record_embed_text(r) for r in part])
        save(conn, [r["record_id"] for r in part], mat, embedder.model_name)
        if report:
            report(min(i + chunk, total), total)
    if report and total == 0:
        report(0, 0)
    return total


def save(conn, ids, mat, model):
    mat = np.asarray(mat, dtype=np.float32)
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.executemany(
            "INSERT OR REPLACE INTO embeddings(record_id, model, dim, vec) VALUES (?,?,?,?)",
            [(rid, model, mat.shape[1], mat[i].tobytes()) for i, rid in enumerate(ids)])
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise


def load_matrix(conn, model, record_ids):
    """Matrix aligned to record_ids (zero rows where no embedding exists) + has-vector mask."""
    found = {}
    for r in conn.execute("SELECT record_id, dim, vec FROM embeddings WHERE model=?", (model,)):
        found[r["record_id"]] = np.frombuffer(r["vec"], dtype=np.float32)
    if not found:
        return np.zeros((len(record_ids), 0), dtype=np.float32), np.zeros(len(record_ids), dtype=bool)
    dim = len(next(iter(found.values())))
    mat = np.zeros((len(record_ids), dim), dtype=np.float32)
    mask = np.zeros(len(record_ids), dtype=bool)
    for i, rid in enumerate(record_ids):
        v = found.get(rid)
        if v is not None:
            mat[i], mask[i] = v, True
    return mat, mask
