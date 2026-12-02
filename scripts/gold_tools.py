#!/usr/bin/env python
"""
gold_tools.py - build a gold set for PatchDiff search and sweep tunable values.

Put in scripts/. Needs DATABASE_URL (a read-only role is fine; this only SELECTs).

WORKFLOW
  1. python scripts/gold_tools.py export
        -> gold_work/export/{stats.json, sample.jsonl, bullets.jsonl}      (send to Claude)
  2. Claude writes gold_work/queries.jsonl (queries only, NO labels). One JSON per line:
        {"qid":"q001","query":"aug recoil nerf","qtype":"exact","filters":{"game":"counter-strike-2"}}
     qtype: exact | paraphrase | semantic | numeric | abbrev | broad | filtered
     filters (optional): {"game": "<slug or appid>", "type": "buff|nerf|bug_fix|new_content|other"}
  3. python scripts/gold_tools.py pool
        -> gold_work/pool/pool_001.jsonl ...   (send to Claude; candidates are shuffled)
  4. Claude judges each candidate 0/1/2 -> gold_work/gold_set.jsonl:
        {"qid","query","qtype","filters","qrels":{"<record_id>":2,"<record_id>":1}}
        2 = directly answers the query, 1 = related but not what was asked, 0/absent = irrelevant
  5. python scripts/gold_tools.py tune --split dev     # sweep tunables, pick settings
     python scripts/gold_tools.py tune --split test --no-sweep --base-json '{...chosen...}'
     python scripts/gold_tools.py ann-recall           # HNSW ef_search vs exact search
     python scripts/gold_tools.py show "aug recoil" --game counter-strike-2   # parity check vs live API

PARITY WITH PRODUCTION (patchdiff/search/*.py, as of the files reviewed)
  - BM25 indexes full_text only; k1=1.5, b=0.75; query tokens are NOT deduplicated.
  - Synonyms: lowercase whitespace-split words of the raw query, matched exactly against the
    six-entry EXPANSIONS table, appended to the raw query string (no dedupe), then tokenized.
  - Dense gets the raw query via query_embed (if the fastembed model has it), no extra prefix.
  - Each retriever returns a pool of 50; RRF k=60, weights (1, 1); filters applied BEFORE retrieval.
  - Small known differences: score ties break toward lower index here (production: higher index),
    and record order here is ORDER BY record_id (production: unordered query).

CAVEAT: BM25 and RRF are re-implemented here so every parameter can be swept. Run `show`
and compare with the live endpoint before trusting numbers.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
WORK = ROOT / "gold_work"
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception:
    pass

SEARCHABLE = "extracted = true AND seg_label = 'change'"
FIELDS = "record_id, appid, game, section, parent, text, full_text, item, stat, change_type, old_value, new_value"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
# Copied from patchdiff/search/service.py (EXPANSIONS)
SYNONYMS = {
    "nerf": ["reduced", "decreased", "lowered"],
    "buff": ["increased", "improved", "raised"],
    "cd": ["cooldown"],
    "dmg": ["damage"],
    "hp": ["health"],
    "ms": ["movement", "speed"],
}

DEFAULT = dict(mode="hybrid", fields="full_text", synonyms=True, k1=1.5, b=0.75,
               prefix=False, rrf_k=60, w_bm25=1.0, w_dense=1.0, depth=50, filter_mode="pre")
# filter_mode is not swept: production always pre-filters.
GRIDS = {
    "mode": ["bm25", "dense", "hybrid"],
    "fields": ["full_text", "text", "full_text,item,stat", "full_text,item,stat,section,parent"],
    "synonyms": [False, True],
    "k1": [0.6, 0.9, 1.2, 1.5, 1.8, 2.2],
    "b": [0.0, 0.25, 0.5, 0.75, 1.0],
    "prefix": [False, True],
    "rrf_k": [5, 10, 20, 40, 60, 100],
    "w_dense": [0.5, 0.75, 1.0, 1.5, 2.0],
    "depth": [10, 20, 50, 100, 200],
}
METRICS = ["ndcg10", "mrr", "recall10", "recall50"]


def expand(query: str) -> str:
    """Mirror of service.expand: append synonyms of whitespace-split lowercase words, no dedupe."""
    extra = [s for w in query.lower().split() for s in SYNONYMS.get(w, [])]
    return " ".join([query, *extra])


# ----------------------------------------------------------------------------- io / db
def read_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def to_arr(v):
    """Convert whatever the driver returns for a vector column into a float32 numpy array."""
    if hasattr(v, "to_numpy"):
        return np.asarray(v.to_numpy(), dtype=np.float32)
    if isinstance(v, str):
        return np.array([float(x) for x in v.strip("[]").split(",")], dtype=np.float32)
    return np.asarray(v, dtype=np.float32)


def connect():
    import psycopg
    from psycopg.rows import dict_row

    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        sys.exit("DATABASE_URL is not set")
    return psycopg.connect(dsn, row_factory=dict_row, autocommit=True, prepare_threshold=None)


def pick_model(conn):
    models = [r["model"] for r in conn.execute("SELECT DISTINCT model FROM embeddings").fetchall()]
    want = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    if not models:
        sys.exit("embeddings table is empty")
    if want not in models:
        print(f"[warn] EMBED_MODEL {want!r} not in table; using {models[0]!r}", file=sys.stderr)
    return want if want in models else models[0]


# ----------------------------------------------------------------------------- export
def cmd_export(a):
    out = WORK / "export"
    out.mkdir(parents=True, exist_ok=True)
    conn = connect()

    def q(sql, p=()):
        return conn.execute(sql, p).fetchall()

    stats = {
        "searchable_total": q(f"SELECT count(*) n FROM records WHERE {SEARCHABLE}")[0]["n"],
        "by_game": q(f"SELECT game, count(*) n FROM records WHERE {SEARCHABLE} GROUP BY game ORDER BY n DESC"),
        "by_change_type": q(f"SELECT change_type, count(*) n FROM records WHERE {SEARCHABLE} GROUP BY 1 ORDER BY n DESC"),
        "seg_label_counts": q("SELECT seg_label, count(*) n FROM records GROUP BY 1 ORDER BY n DESC"),
        "top_items": q(f"SELECT item, count(*) n FROM records WHERE {SEARCHABLE} AND item <> '' GROUP BY 1 ORDER BY n DESC LIMIT 40"),
        "top_stats": q(f"SELECT stat, count(*) n FROM records WHERE {SEARCHABLE} AND stat <> '' GROUP BY 1 ORDER BY n DESC LIMIT 40"),
        "text_len_p50_p90_p99": q(f"SELECT percentile_cont(array[0.5,0.9,0.99]) WITHIN GROUP (ORDER BY length(text)) p FROM records WHERE {SEARCHABLE}")[0]["p"],
        "full_text_len_p50_p90_p99": q(f"SELECT percentile_cont(array[0.5,0.9,0.99]) WITHIN GROUP (ORDER BY length(full_text)) p FROM records WHERE {SEARCHABLE}")[0]["p"],
        "embeddings_by_model": q("SELECT model, count(*) n FROM embeddings GROUP BY 1"),
        "env": {k: os.environ.get(k) for k in ["EMBED_MODEL", "SEG_LOW", "SEG_HIGH", "CASCADE_LLM", "LLM_MODEL", "LLM_BATCH_SIZE"]},
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1, default=str))

    games = max(1, len(stats["by_game"]))
    per_game = math.ceil(a.n / games)
    sample = q(f"""SELECT record_id, game, section, parent, left(text, %s) AS text, item, stat,
                          change_type, old_value, new_value
                   FROM (SELECT *, row_number() OVER (PARTITION BY game ORDER BY random()) rn
                         FROM records WHERE {SEARCHABLE}) t
                   WHERE rn <= %s ORDER BY game, record_id""", (a.max_chars, per_game))
    compact = [{k: v for k, v in r.items() if v not in (None, "")} for r in sample]
    write_jsonl(out / "sample.jsonl", compact)

    per_label = max(1, a.bullets // 2)
    bullets = q("""SELECT record_id, game, section, left(text, %s) AS text, seg_label
                   FROM (SELECT *, row_number() OVER (PARTITION BY seg_label ORDER BY random()) rn
                         FROM records) t WHERE rn <= %s ORDER BY seg_label, record_id""",
                (a.max_chars, per_label))
    write_jsonl(out / "bullets.jsonl", bullets)
    print(f"wrote {out}/stats.json, sample.jsonl ({len(compact)} rows), bullets.jsonl ({len(bullets)} rows)")


# ----------------------------------------------------------------------------- corpus / engine
class Corpus:
    def __init__(self, conn):
        from pgvector.psycopg import register_vector

        register_vector(conn)
        self.rows = conn.execute(f"SELECT {FIELDS} FROM records WHERE {SEARCHABLE} ORDER BY record_id").fetchall()
        self.ids = [r["record_id"] for r in self.rows]
        self.n = len(self.ids)
        self.pos = {rid: i for i, rid in enumerate(self.ids)}
        self.game = np.array([str(r["game"]) for r in self.rows])
        self.appid = np.array([str(r["appid"] or "") for r in self.rows])
        self.ctype = np.array([str(r["change_type"] or "") for r in self.rows])
        self.model = pick_model(conn)
        emb = conn.execute(
            "SELECT e.record_id, e.vec FROM embeddings e JOIN records r ON r.record_id = e.record_id "
            "WHERE e.model = %s AND r.extracted = true AND r.seg_label = 'change'", (self.model,)).fetchall()
        if not emb:
            sys.exit("no embeddings for searchable records")
        self.M = np.zeros((self.n, len(to_arr(emb[0]["vec"]))), np.float32)
        self.have = np.zeros(self.n, bool)
        for r in emb:
            i = self.pos.get(r["record_id"])
            if i is not None:
                self.M[i] = to_arr(r["vec"])
                self.have[i] = True
        if not self.have.all():
            print(f"[warn] {int((~self.have).sum())} searchable records lack embeddings", file=sys.stderr)

    def mask(self, f):
        """Same semantics as service._matches: game matches slug OR appid; type is exact."""
        if not f:
            return None
        m = np.ones(self.n, bool)
        if f.get("game"):
            g = str(f["game"])
            m &= (self.game == g) | (self.appid == g)
        if f.get("type"):
            m &= self.ctype == f["type"]
        return m


def load_tokenizer():
    try:
        from patchdiff.preprocess import tokenize

        tokenize("test 7.36a 10%")
        return tokenize, "patchdiff.preprocess.tokenize"
    except Exception as e:  # noqa: BLE001
        print(f"[warn] using fallback tokenizer ({e}); results will NOT match production", file=sys.stderr)
        rx = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*%?")
        return (lambda s: rx.findall(s.lower())), "fallback regex"


def load_embedder():
    from fastembed import TextEmbedding

    name = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    cache = Path(os.environ.get("EMBED_CACHE_DIR", "models/embed_cache"))
    cache = cache if cache.is_absolute() else ROOT / cache
    m = TextEmbedding(model_name=name, cache_dir=str(cache))

    def embed(text):
        # Production calls query_embed when the model has it, else embed.
        gen = m.query_embed([text]) if hasattr(m, "query_embed") else m.embed([text])
        v = np.array(next(iter(gen)), dtype=np.float32)
        return v / (np.linalg.norm(v) or 1.0)

    return embed, name


class BM25:
    def __init__(self, corpus, fields, tok):
        post = collections.defaultdict(list)
        self.n = corpus.n
        self.dl = np.zeros(self.n)
        cols = fields.split(",")
        for i, r in enumerate(corpus.rows):
            toks = tok(" ".join(str(r.get(c) or "") for c in cols))
            self.dl[i] = len(toks)
            for t, c in collections.Counter(toks).items():
                post[t].append((i, c))
        self.avgdl = float(self.dl.mean()) or 1.0
        self.post = {t: (np.array([d for d, _ in v]), np.array([c for _, c in v], float)) for t, v in post.items()}

    def score(self, qtoks, k1, b):
        # Query tokens are NOT deduplicated (matches production BM25.score).
        s = np.zeros(self.n)
        for t in qtoks:
            if t not in self.post:
                continue
            d, f = self.post[t]
            idf = math.log(1 + (self.n - len(d) + 0.5) / (len(d) + 0.5))
            s[d] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * self.dl[d] / self.avgdl))
        return s


def rank(scores, mask, depth, filter_mode, positive_only):
    s = scores.astype(np.float64).copy()
    if positive_only:
        s[s <= 0] = -np.inf
    if mask is not None and filter_mode == "pre":
        s[~mask] = -np.inf
    order = np.argsort(-s, kind="stable")[:depth]
    idx = [int(i) for i in order if s[i] > -np.inf]
    if mask is not None and filter_mode == "post":
        idx = [i for i in idx if mask[i]]
    return idx


class Engine:
    def __init__(self, corpus, tok, embed):
        self.c, self.tok, self.embed = corpus, tok, embed
        self._bm25, self._qv = {}, {}

    def bm25(self, fields):
        if fields not in self._bm25:
            self._bm25[fields] = BM25(self.c, fields, self.tok)
        return self._bm25[fields]

    def qvec(self, q, prefix):
        key = (q, prefix)
        if key not in self._qv:
            self._qv[key] = self.embed((QUERY_PREFIX if prefix else "") + q)
        return self._qv[key]

    def run(self, q, filters, cfg):
        mask = self.c.mask(filters)
        lists = []
        if cfg["mode"] in ("bm25", "hybrid"):
            toks = self.tok(expand(q) if cfg["synonyms"] else q)
            sc = self.bm25(cfg["fields"]).score(toks, cfg["k1"], cfg["b"])
            lists.append((cfg["w_bm25"], rank(sc, mask, cfg["depth"], cfg["filter_mode"], True)))
        if cfg["mode"] in ("dense", "hybrid"):
            sc = self.c.M @ self.qvec(q, cfg["prefix"])
            sc[~self.c.have] = -np.inf
            lists.append((cfg["w_dense"], rank(sc, mask, cfg["depth"], cfg["filter_mode"], False)))
        if len(lists) == 1:
            return [self.c.ids[i] for i in lists[0][1]]
        fused = collections.defaultdict(float)
        for w, lst in lists:
            for r, i in enumerate(lst, 1):
                fused[i] += w / (cfg["rrf_k"] + r)
        return [self.c.ids[i] for i in sorted(fused, key=lambda i: -fused[i])]


def build():
    conn = connect()
    corpus = Corpus(conn)
    tok, tname = load_tokenizer()
    emb, ename = load_embedder()
    print(f"[info] {corpus.n} searchable records | tokenizer: {tname} | embedder: {ename} ({corpus.model})", file=sys.stderr)
    return conn, corpus, Engine(corpus, tok, emb)


# ----------------------------------------------------------------------------- metrics
def metrics(ranked, qrels):
    rel = {r for r, g in qrels.items() if g > 0}
    hit = lambda k: len(set(ranked[:k]) & rel) / len(rel)  # noqa: E731
    mrr = next((1 / i for i, r in enumerate(ranked, 1) if r in rel), 0.0)
    dcg = sum(qrels.get(r, 0) / math.log2(i + 1) for i, r in enumerate(ranked[:10], 1))
    ideal = sorted(qrels.values(), reverse=True)[:10]
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal, 1))
    return {"ndcg10": dcg / idcg, "mrr": mrr, "recall10": hit(10), "recall50": hit(50)}


def in_split(qid, split):
    h = int(hashlib.md5(qid.encode()).hexdigest(), 16) % 10
    return split == "all" or (split == "dev" and h < 7) or (split == "test" and h >= 7)


def load_gold(path, split):
    gold = []
    for g in read_jsonl(path):
        g["qrels"] = {k: v for k, v in g["qrels"].items()}
        if not any(v > 0 for v in g["qrels"].values()):
            print(f"[warn] {g['qid']} has no relevant records; excluded", file=sys.stderr)
            continue
        if in_split(g["qid"], split):
            gold.append(g)
    if not gold:
        sys.exit("no gold queries after filtering")
    return gold


def evaluate(engine, gold, cfg):
    return {g["qid"]: metrics(engine.run(g["query"], g.get("filters") or {}, cfg), g["qrels"]) for g in gold}


def agg(res):
    return {m: float(np.mean([v[m] for v in res.values()])) for m in METRICS}


def paired_ci(base, new, metric, n=2000, seed=0):
    qids = sorted(base)
    d = np.array([new[q][metric] - base[q][metric] for q in qids])
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ----------------------------------------------------------------------------- pool
def cmd_pool(a):
    _, corpus, engine = build()
    queries = read_jsonl(a.queries)
    rng = random.Random(a.seed)
    systems = {
        "bm25": dict(DEFAULT, mode="bm25"),
        "bm25_nosyn": dict(DEFAULT, mode="bm25", synonyms=False),
        "dense": dict(DEFAULT, mode="dense"),
        "dense_prefix": dict(DEFAULT, mode="dense", prefix=True),
        "hybrid": dict(DEFAULT),
        "hybrid_nosyn": dict(DEFAULT, synonyms=False),
    }
    out = []
    for qd in queries:
        f = qd.get("filters") or {}
        pool = []
        for cfg in systems.values():
            for rid in engine.run(qd["query"], f, cfg)[: a.per_system]:
                if rid not in pool:
                    pool.append(rid)
        mask = corpus.mask(f)
        cand_idx = np.flatnonzero(mask) if mask is not None else np.arange(corpus.n)
        for i in rng.sample(list(cand_idx), min(a.random_neg, len(cand_idx))):
            if corpus.ids[i] not in pool:
                pool.append(corpus.ids[i])
        pool = pool[: a.max_cands]
        rng.shuffle(pool)  # hide rank/system so the judge has no position bias
        cands = []
        for rid in pool:
            r = corpus.rows[corpus.pos[rid]]
            c = {"id": rid, "g": r["game"], "sec": r["section"], "par": r["parent"], "it": r["item"],
                 "st": r["stat"], "ct": r["change_type"], "old": r["old_value"], "new": r["new_value"],
                 "txt": (r["text"] or "")[: a.max_chars]}
            cands.append({k: v for k, v in c.items() if v not in (None, "")})
        out.append({"qid": qd["qid"], "query": qd["query"], "qtype": qd.get("qtype"), "filters": f, "candidates": cands})
    for n, i in enumerate(range(0, len(out), a.batch_size), 1):
        write_jsonl(WORK / "pool" / f"pool_{n:03d}.jsonl", out[i:i + a.batch_size])
    print(f"wrote {len(out)} queries, avg {np.mean([len(o['candidates']) for o in out]):.1f} candidates each -> {WORK / 'pool'}")


# ----------------------------------------------------------------------------- tune
def cmd_tune(a):
    _, _, engine = build()
    gold = load_gold(a.gold, a.split)
    base_cfg = dict(DEFAULT, **json.loads(a.base_json or "{}"))
    print(f"[info] split={a.split} queries={len(gold)} baseline={base_cfg}", file=sys.stderr)
    base = evaluate(engine, gold, base_cfg)
    rows = [("BASELINE", agg(base), None)]
    if not a.no_sweep:
        for param, values in GRIDS.items():
            for v in values:
                if v == base_cfg[param]:
                    continue
                res = evaluate(engine, gold, dict(base_cfg, **{param: v}))
                rows.append((f"{param}={v}", agg(res), paired_ci(base, res, a.metric)))
    hdr = f"| change | nDCG@10 | MRR | R@10 | R@50 | delta {a.metric} [95% CI] |"
    print(hdr + "\n|---|---|---|---|---|---|")
    for name, m, ci in rows:
        d = ""
        if ci:
            flag = " (better)" if ci[1] > 0 else " (worse)" if ci[2] < 0 else ""
            d = f"{ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]{flag}"
        print(f"| {name} | {m['ndcg10']:.3f} | {m['mrr']:.3f} | {m['recall10']:.3f} | {m['recall50']:.3f} | {d} |")
    WORK.mkdir(exist_ok=True)
    with open(WORK / f"tune_{a.split}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["change"] + METRICS + ["delta", "ci_lo", "ci_hi"])
        for name, m, ci in rows:
            w.writerow([name] + [round(m[k], 4) for k in METRICS] + ([round(x, 4) for x in ci] if ci else ["", "", ""]))
    # per-query-type breakdown for the three retrieval modes
    print("\nnDCG@10 by query type (mean, n):")
    per = {md: evaluate(engine, gold, dict(base_cfg, mode=md)) for md in ("bm25", "dense", "hybrid")}
    types = sorted({g.get("qtype") or "?" for g in gold})
    print("| qtype | n | bm25 | dense | hybrid |\n|---|---|---|---|---|")
    for t in types:
        ids = [g["qid"] for g in gold if (g.get("qtype") or "?") == t]
        print(f"| {t} | {len(ids)} | " + " | ".join(f"{np.mean([per[m][i]['ndcg10'] for i in ids]):.3f}" for m in per) + " |")
    print("\nNote: many comparisons were run; trust only deltas whose CI excludes 0, and confirm on --split test.")


# ----------------------------------------------------------------------------- ann-recall
def cmd_ann(a):
    from pgvector.psycopg import register_vector

    conn = connect()
    register_vector(conn)
    model = pick_model(conn)
    if Path(a.gold).exists():
        embed, _ = load_embedder()
        vecs = [embed(g["query"]) for g in read_jsonl(a.gold)]
    else:
        vecs = [r["vec"] for r in conn.execute("SELECT vec FROM embeddings WHERE model=%s ORDER BY random() LIMIT 100", (model,)).fetchall()]

    def run(vec, ef, exact):
        with conn.transaction():
            conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(ef),))
            if exact:
                conn.execute("SELECT set_config('enable_indexscan','off',true), set_config('enable_bitmapscan','off',true)")
            t = time.perf_counter()
            ids = [r["record_id"] for r in conn.execute(
                "SELECT record_id FROM embeddings WHERE model=%s ORDER BY vec <=> %s LIMIT %s", (model, vec, a.k)).fetchall()]
            return ids, (time.perf_counter() - t) * 1000

    exact = [run(v, 40, True)[0] for v in vecs]
    print("| ef_search | recall@%d vs exact | mean ms |\n|---|---|---|" % a.k)
    for ef in a.efs:
        rec, ms = [], []
        for v, ex in zip(vecs, exact):
            ids, t = run(v, ef, False)
            rec.append(len(set(ids) & set(ex)) / max(1, len(ex)))
            ms.append(t)
        print(f"| {ef} | {np.mean(rec):.3f} | {np.mean(ms):.1f} |")
    print("\nUnfiltered ANN only. NOTE: production search does NOT use this path (it uses the in-memory matrix), "
          "so this measures the pgvector index, not the deployed retrieval.")


# ----------------------------------------------------------------------------- show
def cmd_show(a):
    _, corpus, engine = build()
    cfg = dict(DEFAULT, **json.loads(a.cfg or "{}"))
    f = {"game": a.game, "type": a.type}
    for n, rid in enumerate(engine.run(a.query, f, cfg)[: a.k], 1):
        r = corpus.rows[corpus.pos[rid]]
        print(f"{n:2d}. {rid} [{r['game']}] {r['item']}/{r['stat']} ({r['change_type']}) {(r['text'] or '')[:110]}")


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)

    e = sp.add_parser("export")
    e.add_argument("--n", type=int, default=250, help="searchable records to sample (stratified by game)")
    e.add_argument("--bullets", type=int, default=120, help="bullets to sample for classifier labeling")
    e.add_argument("--max-chars", type=int, default=220)
    e.set_defaults(fn=cmd_export)

    pl = sp.add_parser("pool")
    pl.add_argument("--queries", default=str(WORK / "queries.jsonl"))
    pl.add_argument("--per-system", type=int, default=8)
    pl.add_argument("--random-neg", type=int, default=2)
    pl.add_argument("--max-cands", type=int, default=25)
    pl.add_argument("--max-chars", type=int, default=240)
    pl.add_argument("--batch-size", type=int, default=10)
    pl.add_argument("--seed", type=int, default=0)
    pl.set_defaults(fn=cmd_pool)

    t = sp.add_parser("tune")
    t.add_argument("--gold", default=str(WORK / "gold_set.jsonl"))
    t.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    t.add_argument("--metric", choices=METRICS, default="ndcg10")
    t.add_argument("--base-json", default="", help='override baseline, e.g. \'{"k1":1.2,"rrf_k":30}\'')
    t.add_argument("--no-sweep", action="store_true", help="evaluate baseline only (final test run)")
    t.set_defaults(fn=cmd_tune)

    an = sp.add_parser("ann-recall")
    an.add_argument("--gold", default=str(WORK / "gold_set.jsonl"))
    an.add_argument("--k", type=int, default=10)
    an.add_argument("--efs", type=int, nargs="+", default=[10, 20, 40, 80, 160, 320])
    an.set_defaults(fn=cmd_ann)

    s = sp.add_parser("show")
    s.add_argument("query")
    s.add_argument("--game", default="")
    s.add_argument("--type", default="")
    s.add_argument("--k", type=int, default=10)
    s.add_argument("--cfg", default="")
    s.set_defaults(fn=cmd_show)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()