"""Train the segment classifier from teacher labels; evaluate on human gold segments if present.

  python -m patchdiff.distill.train_segment_clf
"""
import argparse

from patchdiff import config
from patchdiff.classifiers.segment_clf import SegmentClassifier
from patchdiff.distill.dataset import read_jsonl, rows_to_arrays
from patchdiff.embeddings.embedder import Embedder
from patchdiff.metrics import prf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(config.LABELS_DIR / "segment_teacher.jsonl"))
    ap.add_argument("--gold", default=str(config.LABELS_DIR / "segment_gold.jsonl"))
    ap.add_argument("--out", default=str(config.SEGMENT_MODEL_PATH))
    ap.add_argument("--min-conf", type=float, default=0.0)
    a = ap.parse_args()

    gold = read_jsonl(a.gold)
    gold_gids = {r["gid"] for r in gold}                      # gold is test-only: never train on it
    rows = [r for r in read_jsonl(a.labels) if r["gid"] not in gold_gids and r.get("confidence", 1) >= a.min_conf]
    if not rows:
        raise SystemExit("No training rows. Run patchdiff.distill.label_segments first.")

    emb = Embedder()
    segs, y, _, _ = rows_to_arrays(rows)
    clf = SegmentClassifier(embed_model=emb.model_name).fit(SegmentClassifier.raw_features(segs, emb), y)
    print(f"trained on {len(rows)} segments ({int(y.sum())} change)")

    if gold:
        gsegs, gy, _, _ = rows_to_arrays(gold)
        pred = (clf.predict_proba(gsegs, emb) >= 0.5).astype(int)
        print("gold:", {k: round(v, 3) if isinstance(v, float) else v for k, v in prf(gy.tolist(), pred.tolist()).items()})
    clf.save(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
