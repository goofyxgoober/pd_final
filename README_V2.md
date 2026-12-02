# PatchDiff v2

## Running as a standalone project (current setup)

v2 reuses three modules from the original project. Copy these into this folder first:

```
patchdiff/records.py      # segment() is used by patchdiff/segmenter.py
patchdiff/preprocess.py   # tokenize() is used by search/hybrid.py and records.py
patchdiff/bm25.py         # BM25 class used by search/index_manager.py
```
and install the original `requirements.txt` as well (records.py imports its LLM libs). `app/dev_server.py` replaces the original `app/server.py`, so the "Edits to existing files" section below only matters when merging back into the original repo.

---

Original overlay notes: drop these files into the repo at the same paths. Only **new** files, except the 5 small edits listed under "Edits to existing files".

## Data flow

```
POST /api/games {appid} ─► jobs table ─► worker process
                                          scrape ─► segment ─► classify ─► extract ─► embed ─► index
GET  /api/jobs/<id> (polled)               │          │           │           │          │       └ bumps meta.index_version
                                       posts.jsonl  records   student clf   local LLM  fastembed     (server reloads)
                                                    (all                   + validators  vectors
                                                  segments)  + LLM fallback  (change only)
```
Search: `BM25(expanded query)` + `Dense(raw query)` → RRF → filters.

## New files

```
requirements-v2.txt  .env.example
patchdiff/
  config.py                 env-driven settings
  db.py                     connect(), transaction(), migrate() (jobs, games, embeddings, meta, new records cols)
  metrics.py                P/R/F1, recall@k, MRR
  segmenter.py              Segment dataclass, segment_post(), build_record_rows()
  features.py               game-agnostic structural features
  classifiers/
    segment_clf.py          embedding+features logistic regression (numpy) + HeuristicClassifier bootstrap
    smoothing.py            context smoothing (evaluated, gave no benefit; section_weight=0, neighbor_weight=0, disabled)
    cascade.py              student -> optional LLM fallback (smoothing disabled)
  distill/
    teacher_prompts.py  dataset.py  label_segments.py  train_segment_clf.py  eval_logo.py
  extraction/
    llm_client.py           local OpenAI-compatible client, constrained JSON w/ fallbacks
    schema.py               JSON schema + prompts      validators.py   anti-hallucination checks
    extractor.py            batched extraction over pending `change` records
  embeddings/
    embedder.py             fastembed wrapper + query LRU       store.py   SQLite blob storage
  search/
    dense.py  fusion.py  hybrid.py  index_manager.py  eval_search.py
  jobs/
    queue.py  limits.py  steam.py  pipeline.py  worker.py
app/
  blueprints.py             register(app)
  api_games.py  api_jobs.py
  templates/_games_panel.html   static/jobs.js  static/jobs.css
scripts/   init_db.py  run_worker.py  scrape_corpus.py  enqueue_weekly.py
tests/     test_v2_core.py
```

## Edits to existing files (not included — I haven't seen their source)

1. `app/server.py`: `from app.blueprints import register; register(app)`; replace the BM25-only ranked-search branch with `IndexManager(...).maybe_reload()` + `searcher.search(raw_q, expanded_q, k, allow=<filter mask>)`. Keep the intent router and `EXPANSIONS` as is.
2. `app/templates/index.html`: `{% include "_games_panel.html" %}` in the left rail; add `jobs.css` / `jobs.js`.
3. `patchdiff/bm25.py`: `load_records` should filter `extracted=1 AND (seg_label IS NULL OR seg_label='change')`.
4. `patchdiff/records.py`: optional; make `save()` call `extraction.validators.validate` so there is one copy of the guardrails.
5. `lambda_ingest/handler.py`: optional; superseded by `scripts/enqueue_weekly.py`.

## Assumptions to verify on first integration

- `records.segment(raw)` returns `(section, depth, parent, text)` tuples (per the old README).
- `BM25.fit(records)` accepts a list of dicts, and exposes `.score(tokens, i)` and `.lens`. `HybridSearcher.bm25_rank` scores every doc; swap in postings lists if it gets slow.
- `data/<appid>_<game>/posts.jsonl` format is unchanged (`steam.py` writes the same fields).

## Run locally

```bash
pip install -r requirements-v2.txt && cp .env.example .env
python scripts/init_db.py
ollama pull qwen2.5:7b-instruct                  # or point LLM_BASE_URL at llama.cpp / vLLM
python scripts/run_worker.py                     # terminal 1
python -m app.dev_server                         # terminal 2; add a game in the UI

# distillation (before the student replaces the heuristic bootstrap)
python scripts/scrape_corpus.py --appids 730 570 1172470 578080 359550 ... --max-posts 400
python -m patchdiff.distill.label_segments --per-game 40 --model <teacher> --base-url <url>
python -m patchdiff.distill.eval_logo
python -m patchdiff.distill.train_segment_clf    # writes models/segment_clf.npz

python -m unittest tests.test_v2_core
```
Without `models/segment_clf.npz` the worker uses `HeuristicClassifier`, so the pipeline works end to end before training.
