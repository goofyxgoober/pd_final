"""Compare BM25 vs dense vs hybrid on a gold query set.

Gold file (jsonl): {"query": "harder to spam smokes", "relevant": ["<record_id>", ...]}
  python -m patchdiff.search.eval_search data/labels/search_gold.jsonl
"""
import sys

from patchdiff import config
from patchdiff.db import connect
from patchdiff.distill.dataset import read_jsonl
from patchdiff.embeddings.embedder import Embedder
from patchdiff.metrics import recall_at_k, reciprocal_rank
from patchdiff.search.index_manager import IndexManager


def main(path):
    gold = read_jsonl(path)
    mgr = IndexManager(lambda: connect(config.DB_PATH), Embedder())
    mgr.maybe_reload()
    ids = [r["record_id"] for r in mgr.records]
    for mode in ("bm25", "dense", "hybrid"):
        rec, rr = [], []
        for g in gold:
            hits = mgr.searcher.search(g["query"], k=10, mode=mode)
            ranked = [ids[i] for i, _ in hits]
            rec.append(recall_at_k(ranked, g["relevant"], 10))
            rr.append(reciprocal_rank(ranked, g["relevant"]))
        n = max(len(gold), 1)
        print(f"{mode:7s} recall@10={sum(rec)/n:.3f}  MRR={sum(rr)/n:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
