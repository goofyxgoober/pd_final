import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psycopg
from dotenv import load_dotenv
from fastembed import TextEmbedding
from psycopg.rows import dict_row

from patchdiff.classifiers.segment_clf import SegmentClassifier
from patchdiff.classifiers.smoothing import smooth
from patchdiff.segmenter import Segment


class EmbedWrapper:
    def __init__(self, emb_model: TextEmbedding):
        self.emb_model = emb_model

    def embed_docs(self, docs):
        vecs = [np.asarray(v, dtype=np.float32) for v in self.emb_model.embed(docs)]
        return np.vstack([v / (np.linalg.norm(v) or 1.0) for v in vecs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="gold_work/bullet_labels.jsonl")
    ap.add_argument("--model", default="models/segment_clf.npz")
    ap.add_argument("--out", default="gold_work/clf_sweep_results.json")
    args = ap.parse_args()

    load_dotenv(".env")
    labels = {
        r["record_id"]: r["mine"]
        for r in map(json.loads, open(args.labels, encoding="utf-8"))
        if r.get("mine") in ("change", "non_change")
    }

    with psycopg.connect(
        os.environ["DATABASE_URL"], row_factory=dict_row, prepare_threshold=None
    ) as conn:
        rows = conn.execute(
            "SELECT record_id, section, parent, text, seg_idx, seg_pos, depth "
            "FROM records WHERE record_id = ANY(%s)",
            (list(labels.keys()),),
        ).fetchall()

    by_id = {r["record_id"]: r for r in rows}
    rids = [rid for rid in labels if rid in by_id]
    print(f"matched {len(rids)} / {len(labels)} labeled records in Postgres")

    segs = [
        Segment(
            int(by_id[rid].get("seg_idx") or i),
            by_id[rid].get("section") or "",
            int(by_id[rid].get("depth") or 0),
            by_id[rid].get("parent") or "",
            by_id[rid].get("text") or "",
            float(by_id[rid].get("seg_pos") or 0.0),
        )
        for i, rid in enumerate(rids)
    ]
    y = np.array([1 if labels[rid] == "change" else 0 for rid in rids])

    clf = SegmentClassifier.load(args.model)
    cache = Path(os.environ.get("EMBED_CACHE_DIR", "models/embed_cache"))
    emb_model = TextEmbedding(
        model_name=os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
        cache_dir=str(cache),
    )

    raw_p = clf.predict_proba(segs, EmbedWrapper(emb_model))
    results = []

    for sw, nw in [(0.0, 0.0), (0.25, 0.2), (0.1, 0.1)]:
        sp = smooth(segs, raw_p, section_weight=sw, neighbor_weight=nw)
        for th in [0.25, 0.35, 0.45, 0.50]:
            pred = (sp >= th).astype(int)
            tp = int(((pred == 1) & (y == 1)).sum())
            fp = int(((pred == 1) & (y == 0)).sum())
            fn = int(((pred == 0) & (y == 1)).sum())
            p = tp / max(1, tp + fp)
            r = tp / max(1, tp + fn)
            f1 = 2 * p * r / max(1e-9, p + r)
            line = (
                f"sw={sw:.2f} nw={nw:.2f} th={th:.2f} -> "
                f"P={p:.3f} R={r:.3f} F1={f1:.3f} (TP={tp} FP={fp} FN={fn})"
            )
            print(line)
            results.append(
                {
                    "section_weight": sw,
                    "neighbor_weight": nw,
                    "threshold": th,
                    "precision": round(p, 4),
                    "recall": round(r, 4),
                    "f1": round(f1, 4),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                }
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "matched_records": len(rids),
        "total_non_unsure_labels": len(labels),
        "positives": int(y.sum()),
        "negatives": int((y == 0).sum()),
        "sweep": results,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()