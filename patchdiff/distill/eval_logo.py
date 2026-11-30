"""Leave-one-game-out evaluation: train on N-1 games, test on the held-out one (= a user's new app id).

  python -m patchdiff.distill.eval_logo
"""
import argparse

import numpy as np

from patchdiff import config
from patchdiff.classifiers.segment_clf import SegmentClassifier
from patchdiff.distill.dataset import read_jsonl, rows_to_arrays
from patchdiff.embeddings.embedder import Embedder
from patchdiff.metrics import prf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(config.LABELS_DIR / "segment_teacher.jsonl"))
    a = ap.parse_args()
    rows = read_jsonl(a.labels)
    segs, y, games, _ = rows_to_arrays(rows)
    X = SegmentClassifier.raw_features(segs, Embedder())
    games = np.asarray(games)
    f1s = []
    for g in sorted(set(games)):
        te, tr = games == g, games != g
        if y[tr].min() == y[tr].max() or te.sum() == 0:
            continue
        clf = SegmentClassifier().fit(X[tr], y[tr])
        m = prf(y[te].tolist(), (clf.predict_proba_X(X[te]) >= 0.5).astype(int).tolist())
        f1s.append(m["f1"])
        print(f"{g:30s} n={int(te.sum()):5d}  P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")
    if f1s:
        print(f"macro F1 over {len(f1s)} held-out games: {np.mean(f1s):.3f}")


if __name__ == "__main__":
    main()
