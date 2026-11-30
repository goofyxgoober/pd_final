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
from patchdiff.db import connect, migrate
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
        out = smooth(segs, [0.9, 0.9, 0.2, 0.9, 0.9])
        self.assertGreater(out[2], 0.2)
        self.assertLess(out[2], 0.9)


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


if __name__ == "__main__":
    unittest.main()
