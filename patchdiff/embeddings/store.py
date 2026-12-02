"""Persist/load record embeddings in Postgres (pgvector), keyed by (record_id, model)."""
import numpy as np

from patchdiff.db import transaction
from patchdiff.embeddings.embedder import record_embed_text

SEARCHABLE = (
    "extracted = true AND (seg_label IS NULL OR seg_label = 'change') "
    "AND (flags IS NULL OR flags NOT LIKE '%llm_error%')"
)


def pending(conn, model, appid=None):
    sql = ("SELECT r.* FROM records r LEFT JOIN embeddings e ON e.record_id = r.record_id AND e.model = %s "
           "WHERE e.record_id IS NULL AND r.extracted = true AND (r.seg_label IS NULL OR r.seg_label = 'change')")
    args = [model]
    if appid is not None:
        sql += " AND r.appid = %s"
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
    with transaction(conn):
        conn.executemany(
            "INSERT INTO embeddings(record_id, model, vec) VALUES (%s, %s, %s) "
            "ON CONFLICT (record_id, model) DO UPDATE SET vec = EXCLUDED.vec",
            [(rid, model, mat[i]) for i, rid in enumerate(ids)],
        )


def load_matrix(conn, model, record_ids):
    """Matrix aligned to record_ids (zero rows where no embedding exists) + has-vector mask."""
    found = {}
    for r in conn.execute("SELECT record_id, vec FROM embeddings WHERE model = %s", (model,)):
        vec = r["vec"]
        if hasattr(vec, "to_numpy"):
            vec = vec.to_numpy()
        elif isinstance(vec, (bytes, memoryview)):
            vec = np.frombuffer(vec, dtype=np.float32)
        elif not isinstance(vec, np.ndarray):
            vec = np.asarray(vec, dtype=np.float32)
        found[r["record_id"]] = vec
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
