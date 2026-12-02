import os
import tempfile
import unittest

import numpy as np

from patchdiff.classifiers.segment_clf import (
    N_STRUCT,
    HeuristicClassifier,
    SegmentClassifier,
)
from patchdiff.classifiers.smoothing import smooth
from patchdiff.db import connect, migrate, transaction
from patchdiff.embeddings import store
from patchdiff.extraction.extractor import _write_row
from patchdiff.extraction.validators import canon, validate
from patchdiff.features import FEATURE_NAMES, featurize
from patchdiff.jobs import queue
from patchdiff.jobs.limits import Rejected, validate_appid
from patchdiff.metrics import prf, recall_at_k, reciprocal_rank
from patchdiff.search.dense import DenseIndex
from patchdiff.search.fusion import rrf
from patchdiff.segmenter import Segment, build_record_rows


def seg(text, section="", parent="", depth=0, pos=0.5, idx=0):
    return Segment(idx, section, depth, parent, text, pos)


class FeatureTest(unittest.TestCase):
    def test_length_and_signals(self):
        f = dict(zip(FEATURE_NAMES, featurize(seg("Reduced recoil from 12 to 10", section="Weapons"))))
        self.assertEqual(len(featurize(seg("x"))), len(FEATURE_NAMES))
        self.assertEqual(f["has_from_to"], 1.0)
        self.assertGreaterEqual(f["change_verbs"], 1)
        self.assertEqual(f["section_change"], 1.0)

    def test_heuristic_separates(self):
        p = HeuristicClassifier().predict_proba([
            seg("Reduced recoil from 12 to 10", section="Weapons"),
            seg("Watch the tournament live! https://twitch.tv/x", section="Community")])
        self.assertGreater(p[0], 0.65)
        self.assertLess(p[1], 0.35)


class ClassifierTest(unittest.TestCase):
    def test_fit_predict_save_load(self):
        rng = np.random.default_rng(0)
        emb = rng.normal(size=(200, 8)).astype(np.float32)
        y = (emb[:, 0] > 0).astype(int)
        X = np.hstack([emb, rng.normal(size=(200, N_STRUCT)).astype(np.float32)])
        clf = SegmentClassifier(embed_model="t").fit(X, y)
        acc = ((clf.predict_proba_X(X) > 0.5) == y).mean()
        self.assertGreater(acc, 0.9)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.npz")
            clf.save(path)
            clf2 = SegmentClassifier.load(path)
            np.testing.assert_allclose(clf.predict_proba_X(X), clf2.predict_proba_X(X))
            self.assertEqual(clf2.embed_model, "t")

    def test_smoothing_pulls_outlier_toward_section(self):
        segs = [seg("a", section="S", idx=i) for i in range(5)]
        out = smooth(segs, [0.9, 0.9, 0.2, 0.9, 0.9], section_weight=0.25, neighbor_weight=0.25)
        self.assertGreater(out[2], 0.2)
        self.assertLess(out[2], 0.9)

    def test_smoothing_disabled_by_default(self):
        segs = [seg("a", section="S", idx=i) for i in range(5)]
        probs = [0.9, 0.9, 0.2, 0.9, 0.9]
        np.testing.assert_allclose(smooth(segs, probs), probs)


class ValidatorTest(unittest.TestCase):
    def test_regex_overrides_llm(self):
        f, flags = validate("AUG: Reduced recoil from 12 to 10", {"item": "AUG", "stat": "recoil", "change_type": "buff",
                                                                     "old_value": "13", "new_value": "10"})
        self.assertEqual((f["old_value"], f["new_value"]), ("12", "10"))
        self.assertIn("regex_override", flags)
        self.assertEqual(f["validated"], 1)

    def test_hallucination_flags(self):
        f, flags = validate("Fixed a crash in the shop", {"item": "AWP", "stat": "", "change_type": "weird",
                                                          "old_value": "5", "new_value": ""})
        self.assertIn("item_not_in_text", flags)
        self.assertIn("bad_change_type", flags)
        self.assertIn("old_value_not_in_text", flags)
        self.assertEqual((f["validated"], f["change_type"]), (0, "other"))

    def test_canon(self):
        self.assertEqual(canon("Mist Coil!"), "mistcoil")


class SearchTest(unittest.TestCase):
    def test_rrf_prefers_agreement(self):
        fused = [d for d, _ in rrf([[1, 2, 3], [2, 9, 1]])]
        self.assertEqual(fused[0], 2)

    def test_dense_search_and_mask(self):
        m = np.array([[1, 0], [0.9, 0.1], [0, 1], [0, 0]], dtype=np.float32)
        idx = DenseIndex(m, has_vec=[True, True, True, False])
        self.assertEqual(idx.search(np.array([1, 0], dtype=np.float32), k=2), [0, 1])
        self.assertEqual(idx.search(np.array([1, 0], dtype=np.float32), k=3, allow=[False, True, True, True])[0], 1)

    def test_metrics(self):
        self.assertEqual(recall_at_k(["a", "b"], ["b", "c"], 2), 0.5)
        self.assertEqual(reciprocal_rank(["a", "b"], ["b"]), 0.5)
        self.assertEqual(prf([1, 1, 0, 0], [1, 0, 1, 0])["f1"], 0.5)


@unittest.skipUnless(os.getenv("DATABASE_URL"), "DATABASE_URL not configured; skipping Postgres queue tests")
class QueueTest(unittest.TestCase):
    def setUp(self):
        self.schema = f"test_{os.urandom(4).hex()}"
        self.conn = connect()
        self.conn.execute(f"CREATE SCHEMA {self.schema}")
        self.conn.execute(f"SET search_path TO {self.schema}, public")
        migrate(self.conn)

    def tearDown(self):
        try:
            self.conn.execute(f"DROP SCHEMA {self.schema} CASCADE")
        finally:
            self.conn.close()

    def test_lifecycle_and_progress(self):
        jid = queue.create_job(self.conn, "730", "CS2", "1.2.3.4")
        self.assertEqual(queue.active_job_for_appid(self.conn, "730")["job_id"], jid)
        job = queue.claim_next(self.conn)
        self.assertEqual((job["job_id"], job["status"]), (jid, "running"))
        self.assertIsNone(queue.claim_next(self.conn))
        queue.set_stage(self.conn, jid, "scrape", "done")
        queue.progress(self.conn, jid, "segment", 5, 10)
        queue.set_stage(self.conn, jid, "segment", "running")
        pub = queue.to_public(queue.get_job(self.conn, jid))
        self.assertAlmostEqual(pub["progress"], round((1 + 0.5) / 6, 3))
        queue.finish(self.conn, jid)
        self.assertIsNone(queue.active_job_for_appid(self.conn, "730"))

    def test_stale_requeue_and_limits(self):
        jid = queue.create_job(self.conn, "570", "Dota", "ip")
        queue.claim_next(self.conn)
        self.conn.execute("UPDATE jobs SET heartbeat_at = '2000-01-01T00:00:00+00:00' WHERE job_id = %s", (jid,))
        self.assertEqual(queue.requeue_stale(self.conn, 60), 1)
        self.assertEqual(queue.get_job(self.conn, jid)["status"], "queued")
        self.assertEqual(queue.recent_submissions(self.conn, "ip"), 1)
        with self.assertRaises(Rejected):
            validate_appid("abc")
        self.assertEqual(validate_appid(" 0730 "), "730")

    def test_record_rows_insert(self):
        post = {"gid": "g1", "title": "Update 7.36a", "url": "u", "date_iso": "2025-01-02T00:00:00+00:00"}
        rows = build_record_rows(post, "570", "dota-2", [seg("Reduced cooldown from 10 to 8", "Heroes", "Abaddon", 1, 0.0, 0)])
        from patchdiff.segmenter import INSERT_SQL
        self.conn.executemany(INSERT_SQL, rows)
        r = self.conn.execute("SELECT version, date, seg_idx, extracted, seg_label FROM records").fetchone()
        self.assertEqual((r["version"], str(r["date"]), r["seg_idx"], bool(r["extracted"]), r["seg_label"]), ("7.36a", "2025-01-02", 0, False, None))

    def test_multi_item_write_row_idempotent_and_pending_embed(self):
        from patchdiff.segmenter import INSERT_SQL

        post = {"gid": "g2", "title": "Patch 1.0", "url": "u", "date_iso": "2025-02-01T00:00:00+00:00"}
        text = "Improved recoil for: ARX, C8, M1014, TCSG12"
        rows = build_record_rows(post, "359550", "r6s", [seg(text, "Weapons", "", 0, 0.0, 0)])
        self.conn.executemany(INSERT_SQL, rows)
        rid = rows[0][0]
        self.conn.execute("UPDATE records SET seg_label = 'change' WHERE record_id = %s", (rid,))

        three_items = [
            {"idx": 0, "item": it, "stat": "recoil", "change_type": "buff", "old_value": "", "new_value": ""}
            for it in ("ARX", "C8", "M1014")
        ]
        # Re-extracting twice must yield 3 rows total with no duplicates.
        with transaction(self.conn):
            _write_row(self.conn, rid, text, three_items)
        with transaction(self.conn):
            _write_row(self.conn, rid, text, three_items)

        out = self.conn.execute(
            "SELECT record_id, parent_record_id, sub_idx, item, extracted FROM records ORDER BY sub_idx"
        ).fetchall()
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0]["record_id"], rid)
        self.assertIsNone(out[0]["parent_record_id"])
        self.assertEqual([r["sub_idx"] for r in out], [0, 1, 2])
        self.assertEqual([r["parent_record_id"] for r in out[1:]], [rid, rid])
        self.assertTrue(all(r["extracted"] for r in out))

        # 4-item re-extraction produces 4 distinct records (sub_idx 0..3) and all are pending embeddings.
        four_items = [
            {"idx": 0, "item": it, "stat": "recoil", "change_type": "buff", "old_value": "", "new_value": ""}
            for it in ("ARX", "C8", "M1014", "TCSG12")
        ]
        with transaction(self.conn):
            _write_row(self.conn, rid, text, four_items)
        out4 = self.conn.execute(
            "SELECT record_id, parent_record_id, sub_idx FROM records ORDER BY sub_idx"
        ).fetchall()
        self.assertEqual(len(out4), 4)
        self.assertEqual(len({r["record_id"] for r in out4}), 4)
        self.assertEqual([r["sub_idx"] for r in out4], [0, 1, 2, 3])
        self.assertEqual([r["parent_record_id"] for r in out4[1:]], [rid, rid, rid])
        self.assertEqual(len(store.pending(self.conn, "BAAI/bge-small-en-v1.5", appid="359550")), 4)

        # Shrinking back to single-item deletes siblings and keeps the original record_id.
        with transaction(self.conn):
            _write_row(self.conn, rid, text, three_items[:1])
        out1 = self.conn.execute("SELECT record_id, parent_record_id, sub_idx FROM records").fetchall()
        self.assertEqual(len(out1), 1)
        self.assertEqual((out1[0]["record_id"], out1[0]["parent_record_id"], out1[0]["sub_idx"]), (rid, None, 0))

    def test_searchable_excludes_llm_error_in_bm25_and_dense(self):
        from patchdiff.search.dense import pgvector_dense_search
        from patchdiff.search.service import SearchState, search
        from patchdiff.segmenter import INSERT_SQL

        post = {"gid": "g3", "title": "Patch 2.0", "url": "u", "date_iso": "2025-03-01T00:00:00+00:00"}
        rows = build_record_rows(post, "730", "counter-strike-2", [
            seg("Kestrel rifle damage increased", "Weapons", "", 0, 0.0, 0),
            seg("Kestrel rifle commentary not extracted", "Weapons", "", 0, 0.1, 1),
            seg("Kestrel rifle skin bundle promo", "Weapons", "", 0, 0.2, 2),
            seg("Kestrel rifle recoil reduced", "Weapons", "", 0, 0.3, 3),
        ])
        self.conn.executemany(INSERT_SQL, rows)
        r_ok, r_err, r_non, r_null = [r[0] for r in rows]

        self.conn.execute(
            "UPDATE records SET seg_label='change', extracted=true, item='Kestrel', flags='multi_item' WHERE record_id=%s",
            (r_ok,),
        )
        self.conn.execute(
            "UPDATE records SET seg_label='change', extracted=true, item='', flags='llm_error' WHERE record_id=%s",
            (r_err,),
        )
        self.conn.execute(
            "UPDATE records SET seg_label='non_change', extracted=true, item='Kestrel', flags='' WHERE record_id=%s",
            (r_non,),
        )
        self.conn.execute(
            "UPDATE records SET seg_label='change', extracted=true, item='Kestrel', flags=NULL WHERE record_id=%s",
            (r_null,),
        )

        vec = np.zeros(384, dtype=np.float32)
        vec[0] = 1.0
        store.save(self.conn, [r_ok, r_err, r_non, r_null], np.vstack([vec, vec, vec, vec]), "test-model")

        dense_ids = {r["record_id"] for r in pgvector_dense_search(self.conn, vec, "test-model", k=10)}
        self.assertEqual(dense_ids, {r_ok, r_null})

        class _StubEmbedder:
            model_name = "test-model"

            def embed_query(self, q):
                return vec

        st = SearchState(embedder=_StubEmbedder())
        for mode in ("bm25", "dense", "hybrid"):
            res = search({"q": "Kestrel rifle", "mode": mode, "k": 10}, self.conn, st)
            got_ids = {r["record_id"] for r in res["results"]}
            self.assertEqual(got_ids, {r_ok, r_null}, mode)


if __name__ == "__main__":
    unittest.main()
