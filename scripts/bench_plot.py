import json, time, argparse, statistics as st
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from patchdiff.metrics import recall_at_k, reciprocal_rank

MODES = ["bm25", "dense", "hybrid"]

def run(base, queries, k):
    out = {m: {"recall": [], "mrr": [], "lat": []} for m in MODES}
    for row in queries:
        for m in MODES:
            params = {"q": row["query"], "mode": m, "k": k}
            if row.get("game"): params["game"] = row["game"]
            t = time.perf_counter()
            r = requests.get(f"{base}/api/search", params=params, timeout=60).json()
            out[m]["lat"].append((time.perf_counter() - t) * 1000)
            ranked = [x["record_id"] for x in r.get("results", [])]
            rel = set(row["relevant"])
            out[m]["recall"].append(recall_at_k(ranked, rel, k))
            out[m]["mrr"].append(reciprocal_rank(ranked, rel))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--base", default="http://localhost:5000")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default="search_bench")
    a = ap.parse_args()

    queries = [json.loads(l) for l in open(a.queries) if l.strip()]
    res = run(a.base, queries, a.k)

    summary = {m: {"recall": st.mean(v["recall"]), "mrr": st.mean(v["mrr"]),
                   "p50_ms": st.median(v["lat"])} for m, v in res.items()}
    json.dump(summary, open(f"{a.out}.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    x = range(len(MODES)); w = 0.38
    ax[0].bar([i - w/2 for i in x], [summary[m]["recall"] for m in MODES], w, label=f"Recall@{a.k}")
    ax[0].bar([i + w/2 for i in x], [summary[m]["mrr"] for m in MODES], w, label="MRR")
    ax[0].set_xticks(list(x)); ax[0].set_xticklabels([m.upper() for m in MODES])
    ax[0].set_ylim(0, 1); ax[0].set_title("Retrieval quality"); ax[0].legend()
    ax[1].bar(MODES, [summary[m]["p50_ms"] for m in MODES], color="#6a5acd")
    ax[1].set_title("Median latency (ms)")
    plt.tight_layout(); plt.savefig(f"{a.out}.png", dpi=200)
    print(f"saved {a.out}.png / {a.out}.json")

if __name__ == "__main__":
    main()