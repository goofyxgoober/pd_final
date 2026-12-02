# PatchDiff v2

> An intelligent, hybrid search engine and structured data extraction pipeline for video game patch notes, changelogs, and balance updates across Steam, powered by Supabase (PostgreSQL + pgvector) and Vercel serverless search.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture & Data Flow](#system-architecture--data-flow)
- [Repository File Structure](#repository-file-structure)
- [Per-File Technical Descriptions](#per-file-technical-descriptions)
  - [Root & Infrastructure](#root--infrastructure)
  - [Documentation & Migration Scripts](#documentation--migration-scripts)
  - [PatchDiff Core (`patchdiff/`)](#patchdiff-core-patchdiff)
  - [Classifiers & Cascades (`patchdiff/classifiers/`)](#classifiers--cascades-patchdiffclassifiers)
  - [Model Distillation (`patchdiff/distill/`)](#model-distillation-patchdiffdistill)
  - [Structured Extraction (`patchdiff/extraction/`)](#structured-extraction-patchdiffextraction)
  - [Embedding Pipeline (`patchdiff/embeddings/`)](#embedding-pipeline-patchdiffembeddings)
  - [Search & Retrieval (`patchdiff/search/`)](#search--retrieval-patchdiffsearch)
  - [Asynchronous Job Engine (`patchdiff/jobs/`)](#asynchronous-job-engine-patchdiffjobs)
  - [Web Application (`app/`)](#web-application-app)
  - [Maintenance & CLI Scripts (`scripts/`)](#maintenance--cli-scripts-scripts)
  - [Test Suite (`tests/`)](#test-suite-tests)
- [Database Schema](#database-schema)
- [REST API Reference](#rest-api-reference)
- [Configuration Guide (`.env`)](#configuration-guide-env)
  - [Environment Variables](#environment-variables)
  - [Which Connection String to Use](#which-connection-string-to-use)
  - [Local-Only vs. Deployed Variables](#local-only-vs-deployed-variables)
- [Installation & Quick Start](#installation--quick-start)
- [Deploying Search to Vercel](#deploying-search-to-vercel)
- [CI/CD & Testing Guide](#cicd--testing-guide)
- [Security Notes](#security-notes)
- [Distillation & Model Training Workflow](#distillation--model-training-workflow)
- [Running Tests](#running-tests)

---

## Overview

Game patch notes published on platforms like Steam are notoriously messy: essential weapon stat adjustments, character nerfs, and bug fixes are intermingled with marketing copy, merchandise promotions, esports tournament broadcasts, community fan-art highlights, and vague header text.

**PatchDiff v2** transforms these unorganized Steam community announcements into a fine-grained, structured queryable database. It segments raw announcement posts, filters out non-patch noise using a lightweight distilled student classifier, extracts structured entities (game item, attribute changed, old/new values, change type) using the OpenAI API (`gpt-4o-mini`) or local OpenAI-compatible endpoints with strict anti-hallucination guardrails, generates ONNX-based dense vector embeddings, stores them natively in **Supabase (PostgreSQL 16 + pgvector)**, and exposes a high-precision **Hybrid Search (BM25 + Dense + Reciprocal Rank Fusion)** interface served through a low-latency Vercel serverless search function.

The ingestion pipeline (scraping, segmentation, classification, LLM extraction, and embedding generation) and the optional local Flask development server run locally, while search queries hit the deployed Vercel serverless search endpoint connecting to Supabase with a dedicated least-privilege read-only role (`search_ro`).

---

## Key Features

- **Supabase Postgres with Native `pgvector`**:
  - Replaces legacy SQLite storage with managed PostgreSQL 16 on Supabase.
  - Dense text embeddings are stored as native `vector(384)` types in the `embeddings` table.
  - Accelerates semantic search using an **HNSW cosine similarity index** (`embeddings_hnsw` using `vector_cosine_ops`, $m = 16, ef_{\text{construction}} = 64$) with sub-millisecond retrieval.
  - Zero local binary blobs in production.

- **Resilient Postgres Job Queue with `FOR UPDATE SKIP LOCKED`**:
  - Manages game ingestion pipelines through 6 atomic, idempotent stages: `scrape` $\to$ `segment` $\to$ `classify` $\to$ `extract` $\to$ `embed` $\to$ `index`.
  - Workers atomically claim jobs using Postgres `FOR UPDATE SKIP LOCKED`, preventing concurrency race conditions without locking tables.
  - Tracks per-stage progress (`done` and `total` counters) via native `jsonb` columns (`stages_json`).
  - Automatic worker crash recovery via periodic heartbeat tracking (`heartbeat_at`) and automated requeue of stale jobs (`requeue_stale`).
  - Client abuse protection with IP-based hourly submission rate limiting and maximum queue depth throttling.

- **Serverless Search Function**:
  - Low-latency serverless search endpoint (Vercel Python Function via `api/search.py`) exposing `GET /api/search` behind a static frontend.
  - Constructs the in-memory BM25 index on cold start, caching it across warm invocations. Automatically checks `meta.index_version` at most once every 60 seconds (`ensure_fresh`) and rebuilds only when workers index new changes.
  - Bundles the ONNX `BAAI/bge-small-en-v1.5` embedder via `fastembed` without heavy PyTorch or GPU dependencies.
  - Connects to Supabase Transaction Pooler (port 6543) using the dedicated read-only `search_ro` role with `prepare_threshold=None`.
  - Enforces strict input validation: 200-character query limit, clamped $k \in [1, 50]$, and strict mode whitelisting (`hybrid`, `bm25`, `dense`).
  - Thread-safe synchronization with `threading.Lock` around search execution to handle concurrent Fluid Compute invocations safely.
  - Edge CDN caching (`s-maxage=60, stale-while-revalidate=300`) on 200 responses and graceful HTTP 429 rate limit backoff.

- **Multi-Stage Distilled Classifier Cascade**:
  - Replaces slow, costly LLM classification during ingestion with an ultra-fast NumPy-based logistic regression classifier (`SegmentClassifier`) trained on 20 game-agnostic structural features and dense text embeddings.
  - Context smoothing was evaluated and gave no benefit, so `section_weight` and `neighbor_weight` are set to 0 (disabled).
  - Zero-dependency bootstrap fallback (`HeuristicClassifier`) allows the system to ingest data out-of-the-box before any distilled model is trained.
  - Optional LLM fallback band for uncertain predictions (`SEG_LOW < p < SEG_HIGH`).

- **Constrained LLM Extraction with Strict Guardrails**:
  - Uses the OpenAI API (`gpt-4o-mini`) or local OpenAI-compatible endpoints with constrained JSON schema decoding to parse multi-item patch notes into one structured record per item changed (`parent_record_id`, `sub_idx`).
  - Applies a deterministic anti-hallucination validation layer (`validators.py`) using a fast contiguous substring check followed by normalized token-level matching (folding curly quotes, stripping quotes/apostrophes/hyphens, and simple trailing-`s` plural stemming) so shared-modifier splits validate without allowing hallucinated tokens.
  - Per-item regex overrides (`_pick`) prioritize exact text patterns (e.g., `from X to Y`, `X -> Y`) belonging to each item over LLM outputs when discrepancies occur, while `item_looks_like_list`, `multi_item`, and `regex_override` act as informational flags.

- **Hybrid Search Engine with Reciprocal Rank Fusion (RRF)**:
  - Fuses keyword search (BM25 with gaming synonym query expansion such as `cd` $\to$ `cooldown`, `nerf` $\to$ `reduced/decreased`) with semantic dense vector search.
  - Fuses rankings with Reciprocal Rank Fusion ($k_{\text{rrf}} = 60$).
  - Graceful degradation: falls back to BM25 if dense retrieval or vector models encounter errors.

---

## System Architecture & Data Flow

```mermaid
flowchart TD
    Browser(["Browser Client"])
    
    subgraph Deployed_Search ["Deployed Vercel Serverless Search Architecture"]
        Browser -->|"GET /api/search"| SearchFunc["Search Function (Vercel: api/search.py)"]
        SearchFunc -->|"service.search()"| SharedService["patchdiff/search/service.py"]
        SharedService -->|"Fit on cold start"| BM25["In-Memory BM25 Index"]
        SharedService -->|"bge-small-en-v1.5"| ONNX["FastEmbed ONNX Embedder"]
        SharedService -->|"RRF (k=60)"| RRF["Reciprocal Rank Fusion"]
    end

    subgraph Local_App ["Local Environment (Worker, Dev Server, Ollama)"]
        Browser -->|"POST /api/games<br/>GET /api/jobs/:id"| FlaskApp["Local Flask Dev Server (app/dev_server.py)"]
        Worker["Worker Process (scripts/run_worker.py)"] -->|"claim_next() (SKIP LOCKED)"| QueueLogic["patchdiff/jobs/queue.py"]
        Worker --> S1["1. Scrape (Steam News API)"]
        S1 --> S2["2. Segment (HTML/BBCode Parser)"]
        S2 --> S3["3. Classify (Student CLF)"]
        S3 --> S4["4. Extract (LLM + Validators)"]
        S4 --> S5["5. Embed (FastEmbed ONNX)"]
        S5 --> S6["6. Index (Bump meta.index_version)"]
    end

    subgraph Supabase_DB ["Supabase (PostgreSQL 16 + pgvector)"]
        SharedService -->|"Port 6543 Transaction Pooler<br/>(search_ro role: SELECT only)"| DB_RO[("Supabase DB (search_ro)")]
        FlaskApp -->|"Port 5432 / 6543 (Session/Transaction Pooler)"| DB_RW[("Supabase DB (Read/Write)")]
        QueueLogic -->|"UPDATE jobs ... FOR UPDATE SKIP LOCKED"| DB_RW
        S2 -->|"INSERT records"| DB_RW
        S3 -->|"UPDATE records (seg_label)"| DB_RW
        S4 -->|"UPDATE records (extracted)"| DB_RW
        S5 -->|"INSERT embeddings (pgvector)"| DB_RW
        S6 -->|"UPDATE meta (index_version)"| DB_RW
    end
```

### Data Flow Walkthrough
1. **Local Ingestion (Local Worker)**:
   - When a user submits a game AppID (`POST /api/games`), the local Flask app enqueues a job in the Supabase `jobs` table.
   - The local background worker (`scripts/run_worker.py`) atomically claims jobs using `FOR UPDATE SKIP LOCKED`.
   - The worker executes 6 idempotent stages: fetches patch announcements from Steam, segments text into bullets, classifies changes using `SegmentClassifier`, extracts structured fields using LLM (`gpt-4o-mini`), computes 384-dimensional dense vectors with `FastEmbed`, and inserts vectors directly into the Supabase `embeddings` table (`vector(384)`).
   - Finally, the worker updates `meta.index_version` to alert search instances that new data is available.
2. **Serverless Retrieval (Deployed Search Function)**:
   - The browser sends search queries directly to the deployed serverless search endpoint (`GET /api/search` on Vercel).
   - The function reads records from Supabase using the read-only `search_ro` role through the Supabase Transaction Pooler (port 6543).
   - On cold start, the function builds the BM25 index in memory and initializes the ONNX embedder. It checks `meta.index_version` every 60 seconds (`ensure_fresh`), rebuilding only when new records are indexed.
   - The function runs hybrid retrieval (synonym-expanded BM25 + dense search), fuses results via RRF, filters by game/type, and returns ranked JSON results with sub-second latency.

---

## Repository File Structure

```
patchdiff_v2/
├── .env.example                     # Environment template with Supabase pooler & search config
├── requirements.txt                 # Search-only pinned dependencies for Vercel deployment
├── requirements-v2.txt              # Complete dependencies (worker, extraction, dev server, tests)
├── vercel.json                      # Vercel Function configuration (maxDuration, includes, excludes)
├── .vercelignore                    # Exclusions for Vercel deployment packaging
├── README.md                        # Master application documentation
├── README_V2.md                     # Historical integration overlay notes (legacy)
├── ruff.txt                         # Linter configuration notes / cache
│
├── api/                             # Vercel Serverless Function entrypoints
│   ├── search.py                    # Serverless Python search adapter (BaseHTTPRequestHandler)
│   ├── stats.py                     # List games with record counts (fast cold start, no ML dependencies)
│   ├── timeline.py                  # Item patch history and type breakdown (fast cold start, no ML dependencies)
│   └── record.py                    # Single-record patch notes lookup (fast cold start, no ML dependencies)
│
├── public/                          # Static web frontend for Vercel deployment
│   ├── index.html                   # Reconstructed v1 ledger layout search interface
│   ├── app.js                       # Frontend controller (relative /api requests, timeline & patch-notes views, XSS safe)
│   ├── style.css                    # Dark/light ledger styling with self-hosted font faces
│   └── fonts/                       # Self-hosted Big Shoulders Display & Public Sans woff2 files
│
├── docs/                            # In-depth architectural & deployment guides
│   └── vercel_search.md             # Vercel serverless search architecture, checklist & troubleshooting
│
├── supabase/                        # Database migrations & schemas
│   └── migrations/                  # Versioned PostgreSQL + pgvector migrations
│       ├── 20261129000000_init_patchdiff.sql       # Tables (games, records, embeddings, jobs, meta), HNSW index, RLS
│       ├── 20261129000001_create_search_ro_role.sql # Least-privilege search_ro role & SELECT grants
│       └── 20261201000000_multi_item_records.sql   # parent_record_id, sub_idx, and partial parent index
│
├── .github/workflows/               # GitHub Actions CI/CD automation
│   ├── ci.yml                       # PR validation (ruff, DB-free unit tests, pg16 pgvector service container, handler tests)
│   └── smoke.yml                    # Production deployment smoke test triggered on deployment_status
│
├── patchdiff/                       # Core library package
│   ├── __init__.py                  # Package marker
│   ├── config.py                    # Environment variables (DATABASE_URL, pools, limits, LLM, embedder)
│   ├── db.py                        # psycopg v3 connection helper, pooling, pgvector registration, migrations runner
│   ├── labels.py                    # Weak labeling heuristics & gold post candidate generation
│   ├── records.py                   # Segment parser, schema definition, and legacy extraction routines
│   ├── preprocess.py                # BBCode/HTML markup cleaner and tokenization pipeline
│   ├── bm25.py                      # Pure-Python Okapi BM25 implementation
│   ├── segmenter.py                 # Segment dataclass & SQL row builder
│   ├── features.py                  # 20 game-agnostic structural segment features
│   ├── metrics.py                   # Evaluation metrics (P/R/F1, Recall@K, MRR)
│   │
│   ├── classifiers/                 # Bullet classification cascade
│   │   ├── __init__.py              # Package marker
│   │   ├── segment_clf.py           # Logistic regression classifier & Heuristic bootstrap
│   │   ├── smoothing.py             # Context smoothing (disabled: section_weight=0, neighbor_weight=0)
│   │   └── cascade.py               # Classifier cascade (Student -> optional LLM fallback; smoothing disabled)
│   │
│   ├── distill/                     # Teacher-student model distillation (dev-time)
│   │   ├── __init__.py              # Package marker
│   │   ├── teacher_prompts.py       # Prompts and JSON schema for teacher LLM
│   │   ├── dataset.py               # Dataset serialization and JSONL readers
│   │   ├── label_segments.py        # Offline script to generate teacher labels
│   │   ├── train_segment_clf.py     # Script to fit and save student classifier weights
│   │   └── eval_logo.py             # Leave-One-Game-Out cross-validation benchmark
│   │
│   ├── extraction/                  # Per-bullet structured change extraction
│   │   ├── __init__.py              # Package marker
│   │   ├── schema.py                # JSON schema, system prompts & few-shot examples
│   │   ├── llm_client.py            # OpenAI API client / local endpoint client with fallback decoding
│   │   ├── validators.py            # Deterministic anti-hallucination checks & regex overrides
│   │   └── extractor.py             # Batched pipeline for extracting pending records
│   │
│   ├── embeddings/                  # Vector embeddings
│   │   ├── __init__.py              # Package marker
│   │   ├── embedder.py              # FastEmbed ONNX wrapper with LRU query cache
│   │   └── store.py                 # Postgres pgvector persistence & matrix loading
│   │
│   ├── search/                      # Hybrid retrieval engine
│   │   ├── __init__.py              # Package marker
│   │   ├── service.py               # Shared search service (parameter validation, SearchState, RRF, filters)
│   │   ├── dense.py                 # Vector cosine similarity index & direct pgvector SQL retrieval
│   │   ├── fusion.py                # Reciprocal Rank Fusion (RRF) algorithm
│   │   ├── hybrid.py                # Hybrid orchestrator combining BM25 and Dense search with latency telemetry
│   │   ├── index_manager.py         # In-memory index cache refreshed on meta.index_version bump
│   │   └── eval_search.py           # Retrieval benchmark script (Recall@K, MRR)
│   │
│   └── jobs/                        # Ingestion pipeline & job queue
│       ├── __init__.py              # Package marker
│       ├── limits.py                # AppID validation & IP submission rate limiting
│       ├── queue.py                 # Postgres FOR UPDATE SKIP LOCKED job queue & JSONB progress
│       ├── steam.py                 # Steam News API scraper with pagination & date jumping
│       ├── pipeline.py              # Multi-stage orchestrator (scrape -> index)
│       └── worker.py                # Continuous background worker daemon
│
├── app/                             # Local web interface & API layer (Flask)
│   ├── __init__.py                  # Flask application package marker
│   ├── blueprints.py                # Blueprint registration & connection pool manager
│   ├── api_games.py                 # POST /api/games & GET /api/games endpoints
│   ├── api_jobs.py                  # GET /api/jobs/<id> & GET /api/games/<appid>/job
│   ├── dev_server.py                # Standalone Flask dev server (/api/search, /api/stats, /api/timeline, /api/record)
│   └── templates/                   # Jinja2 HTML templates
│       └── dev_index.html           # Minimal dev UI with search box and mode selector
│
├── scripts/                         # Maintenance and automation scripts
│   ├── fetch_model.py               # Pre-downloads FastEmbed ONNX model weights at build time
│   ├── init_db.py                   # Applies Supabase / Postgres migrations from supabase/migrations/
│   ├── run_worker.py                # Entrypoint to run the ingestion background worker
│   ├── migrate_sqlite_to_pg.py      # Data migration from SQLite to Supabase with verification
│   ├── smoke_search.py              # Automated smoke probe & 25-request concurrent burst probe
│   ├── scrape_corpus.py             # Standalone bulk scraper for corpus generation (offline)
│   ├── make_queries.py              # Query set generator for search evaluation
│   ├── bench_plot.py                # Plotting utility for benchmark results
│   └── enqueue_weekly.py            # Maintenance script to re-enqueue tracked games
│
├── tests/                           # Unit and integration test suite
│   ├── __init__.py                  # Package marker
│   ├── test_v2_core.py              # Unit & Postgres queue integration test suite
│   ├── test_multi_item.py           # DB-free multi-item extraction, token validation & prompt tests
│   └── test_vercel_handler.py       # Vercel search handler tests (HTTP contract, 400s, k clamping, caching)
│
├── data/                            # Runtime data directory
│   ├── patchdiff.db                 # Historical SQLite database (for migration to Postgres)
│   ├── labels/                      # Training labels, candidate sets, uncertain sample logs
│   └── <appid>_<slug>/              # Scraped game posts (posts.jsonl)
│
└── models/                          # Serialized models and embedding caches
    ├── segment_clf.npz              # Trained student classifier weights (generated)
    └── embed_cache/                 # Cached ONNX model weights from FastEmbed (~64 MB)
```

---

## Per-File Technical Descriptions

### Root & Infrastructure

- **`requirements.txt`**
  Search-only pinned runtime dependencies for the Vercel serverless function (`numpy==2.0.2`, `fastembed==0.5.1`, `psycopg[binary]==3.2.3`, `pgvector==0.3.6`, `python-dotenv==1.0.1`). Excludes heavy packages like `openai`, `Flask`, and `boto3` to keep function bundle size and cold-start latency low.

- **`requirements-v2.txt`**
  Declares all dependencies for local worker operation, dev server, model training, and testing: `numpy>=1.26`, `fastembed>=0.3` (ONNX vector embedding inference without PyTorch), `openai>=1.30`, `requests>=2.31`, `Flask>=3.0`, `psycopg[binary]>=3.1`, `psycopg-pool>=3.2`, `pgvector>=0.3.0`, and `python-dotenv>=1.0`.

- **`.env.example`**
  Complete environment variable template covering Supabase connection strings (session pooler port 5432 vs. transaction pooler port 6543), connection pool sizes, search backend settings, OpenAI API configuration, and rate limits.

- **`vercel.json` & `.vercelignore`**
  Vercel project configuration configuring serverless Python functions (`api/search.py`, `api/stats.py`, `api/timeline.py`, `api/record.py`). `api/search.py` bundles `models/embed_cache/**` and search modules, while `api/stats.py`, `api/timeline.py`, and `api/record.py` exclude embedding models to ensure minimal bundle size and instantaneous cold starts.

- **`api/search.py`, `api/stats.py`, `api/timeline.py`, `api/record.py`**
  Serverless Python functions for Vercel using `BaseHTTPRequestHandler`. `search.py` evaluates hybrid BM25 + dense vector ranking with thread safety across concurrent Fluid Compute executions. `stats.py`, `timeline.py`, and `record.py` run lightweight parameterized SQL queries against `search_ro` with no ML dependencies. All 200 responses emit `Cache-Control: public, s-maxage=...` headers.

- **`public/` (`index.html`, `app.js`, `style.css`, `fonts/`)**
  Static web frontend mirroring the v1 changelog ledger interface. Features self-hosted Big Shoulders Display and Public Sans fonts (`public/fonts/`), 2-column responsive layout, interactive filters (game, 4-digit years, change types), item timeline inspection, on-click patch-notes detail panel (fetching `/api/record` with linked post title, date/version, `full_text`, and highlighted change text), specimen preview, and safe DOM construction (`createElement` / `textContent`).

> [!IMPORTANT]
> **Do not rename the lowercase model folder `models/embed_cache/models--qdrant--bge-small-en-v1.5-onnx-q`**: FastEmbed resolves model weights via offline cache matching this exact lowercase path on Linux. Changing the casing causes cache misses and runtime download failures on read-only serverless filesystems.

- **`README_V2.md`**
  *(Legacy)* Historical integration notes documenting the transition from the original prototype into v2.

---

### Documentation & Migration Scripts

- **`docs/vercel_search.md`**
  Comprehensive deployment and operations guide for deploying the search service as a Vercel serverless function, including dashboard checklists, bundle size optimization, and troubleshooting.

- **`scripts/fetch_model.py`**
  Build-time pre-caching utility that downloads and verifies FastEmbed model weights into `models/embed_cache`, ensuring zero downloads at request runtime.

- **`scripts/migrate_sqlite_to_pg.py`**
  Production migration utility:
  - Connects to source SQLite database (`data/patchdiff.db`) and target Supabase Postgres instance.
  - Automatically executes schema migrations via `migrate(p_conn)`.
  - Migrates `games`, `jobs`, `records`, `embeddings`, and `meta` in batched transactions.
  - Converts raw IEEE 754 float32 binary blobs from SQLite embeddings into native NumPy arrays and inserts them into `embeddings (record_id, model, vec)` as `vector(384)`.
  - Performs an automated count verification across all 5 tables (`verify()`), reporting `MATCH` or `DIFF`.

- **`scripts/smoke_search.py`**
  Search endpoint verification utility:
  - Probes target URL (either local Flask `/api/search` or deployed serverless `/api/search`).
  - Measures cold-start latency and verifies HTTP 200 payload structure.
  - Executes a 25-request concurrent burst probe using a thread pool, verifying rate limits (HTTP 429) without 5xx server errors.

---

### PatchDiff Core (`patchdiff/`)

- **`patchdiff/config.py`**
  Centralizes environment variable parsing with defaults:
  - Reads `DATABASE_URL` (with backward-compatible `DB_PATH` alias).
  - Configures connection pool sizes: `DB_POOL_MIN` (default 1) and `DB_POOL_MAX` (default 10).
  - Search backend flags: `SEARCH_BACKEND` (`"local"` or `"vercel"`) and `SEARCH_API_URL`.
  - LLM configuration (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, `LLM_BATCH_SIZE`), FastEmbed models, cascade thresholds, and operational limits.

- **`patchdiff/db.py`**
  Postgres + Supabase (pgvector) connection helper, connection pooling, and migrations:
  - Connects via `psycopg` v3 using `row_factory=dict_row` and `autocommit=True`.
  - Registers pgvector types via `pgvector.psycopg.register_vector(conn)` on newly established connections.
  - Supports `prepare_threshold=None` to disable prepared statements, required when connecting through the Supabase Transaction Pooler (port 6543).
  - `get_pool()`: Thread-safe `psycopg_pool.ConnectionPool` for local Flask server.
  - `migrate(conn)`: Applies versioned SQL migration files sequentially from `supabase/migrations/*.sql` within atomic transactions.
  - Metadata helpers: `get_meta()`, `set_meta()`, and `bump_index_version()` (updates `index_version` in `meta` table with high-resolution timestamp).

- **`patchdiff/labels.py`**
  Regex heuristics for weak-labeling announcement titles (`PATCH_TITLE` vs. `NOT_PATCH_TITLE`) and candidate generation (`make_gold_candidates()`).

- **`patchdiff/records.py`**
  *(Partially Legacy)* Original text segmenter, record schema definitions, and legacy extraction routines.

- **`patchdiff/preprocess.py`**
  Text cleaning regular expressions (stripping BBCode, images, and HTML) and standard tokenizer (`tokenize()`) preserving game version tags (e.g., `7.36a`) and percentages while removing stopwords.

- **`patchdiff/bm25.py`**
  Pure-Python Okapi BM25 implementation ($k_1=1.5, b=0.75$) with in-memory inverted document frequency (IDF) index construction.

- **`patchdiff/segmenter.py`**
  High-level announcement segmentation engine. Parses post body HTML/BBCode into discrete structural bullet segments (`Segment`), builds row tuples for database insertion (`build_record_rows()`), and prepares data for feature extraction.

- **`patchdiff/features.py`**
  Extracts 20 game-agnostic structural, syntactic, and position features from a segment (e.g. `has_numeric`, `has_from_to`, `change_verbs`, `is_header`, `has_url`).

- **`patchdiff/metrics.py`**
  Evaluation metrics: precision, recall, F1, Recall@K, and Reciprocal Rank (MRR).

---

### Classifiers & Cascades (`patchdiff/classifiers/`)

- **`patchdiff/classifiers/segment_clf.py`**
  Student classifier implementation using NumPy logistic regression. Supports saving/loading model weights (`.npz`). Includes `HeuristicClassifier` fallback.

- **`patchdiff/classifiers/smoothing.py`**
  Context smoothing was evaluated and gave no benefit, so `section_weight` and `neighbor_weight` are set to 0 (disabled). Kept in the repository for reference.

- **`patchdiff/classifiers/cascade.py`**
  Classification cascade:
  1. Student logistic regression inference (`p = clf.predict_proba(segs)`).
  2. Context smoothing (`smooth()`) is disabled (`section_weight=0`, `neighbor_weight=0`; context smoothing was evaluated and gave no benefit).
  3. LLM fallback band: If `CASCADE_LLM=1` and `SEG_LOW < p < SEG_HIGH`, queries the LLM to disambiguate uncertain bullets.

---

### Model Distillation (`patchdiff/distill/`)

- **`patchdiff/distill/dataset.py`**
  Dataset helpers to load/save JSONL training datasets for teacher and student models.

- **`patchdiff/distill/teacher_prompts.py`**
  Prompts and JSON schema used by teacher LLMs to produce gold labels on unlabelled post segments.

- **`patchdiff/distill/label_segments.py`**
  CLI tool to iterate unlabelled announcement segments and fetch teacher labels via LLM.

- **`patchdiff/distill/train_segment_clf.py`**
  Training script: featurizes segments with `FastEmbed` embeddings + structural features, fits `SegmentClassifier`, and saves weights to `models/segment_clf.npz`.

- **`patchdiff/distill/eval_logo.py`**
  Leave-One-Game-Out cross-validation script evaluating generalization across distinct game titles.

---

### Structured Extraction (`patchdiff/extraction/`)

- **`patchdiff/extraction/schema.py`**
  Structured JSON extraction schema and system prompts for per-item LLM parsing (`idx`, `item`, `stat`, `change_type`, `old_value`, `new_value`), returning multiple records sharing the same `idx` when a bullet lists multiple items.

- **`patchdiff/extraction/llm_client.py`**
  OpenAI API client wrapper supporting streaming, batched inference, timeout controls, and structured output formats.

- **`patchdiff/extraction/validators.py`**
  Deterministic anti-hallucination validation layer (`validate()`): checks extracted items via a fast contiguous substring check followed by normalized token-level matching (lowercase, curly-quote folding, quote/apostrophe/hyphen stripping, simple trailing-`s` plural stemming), enforces canonical change types (`buff`, `nerf`, `bug_fix`, `new_content`, `other`), flags unsplit list-like items (`item_looks_like_list`, informational) and missing values, and applies per-item regex overrides (`_pick`, `_UNIT`).

- **`patchdiff/extraction/extractor.py`**
  Batched pipeline: queries database for unextracted records (`extracted = false`), batches bullets for LLM extraction, applies validators, drops `item_not_in_text` items when a bullet yields at least one valid item, updates the parent row (`sub_idx = 0`), and inserts sibling rows (`parent_record_id`, `sub_idx`, `MAX_ITEMS_PER_BULLET = 20`) idempotently.

---

### Embedding Pipeline (`patchdiff/embeddings/`)

- **`patchdiff/embeddings/embedder.py`**
  FastEmbed ONNX embedding model wrapper (`BAAI/bge-small-en-v1.5`) generating 384-dimensional $L_2$-normalized float32 vectors with an in-memory LRU query cache.

- **`patchdiff/embeddings/store.py`**
  PostgreSQL `vector(384)` persistence helpers: inserts embeddings, loads embedding matrices into memory, and defines the `SEARCHABLE` SQL condition (`extracted = true AND (seg_label IS NULL OR seg_label = 'change') AND (flags IS NULL OR flags NOT LIKE '%llm_error%')`).

---

### Search & Retrieval (`patchdiff/search/`)

- **`patchdiff/search/service.py`**
  Shared core search service: parameter validation (`validate_params`), gaming term query expansion (`expand`), `SearchState` index caching and refreshing (`ensure_fresh`), and hybrid query dispatch (`search`).

- **`patchdiff/search/dense.py`**
  Dense index representation: in-memory dot product ranking against normalized embedding matrix and direct PostgreSQL pgvector cosine similarity retrieval.

- **`patchdiff/search/fusion.py`**
  Reciprocal Rank Fusion (RRF) algorithm combining ranked lists from BM25 and dense search into unified scores ($k_{\text{rrf}} = 60$).

- **`patchdiff/search/hybrid.py`**
  Hybrid orchestrator: runs BM25 and dense search in parallel, applies RRF, and collects telemetry latencies.

- **`patchdiff/search/index_manager.py`**
  Singleton index manager handling thread-safe caching of BM25 and dense matrices, refreshing on `meta.index_version` updates.

- **`patchdiff/search/eval_search.py`**
  Search evaluation benchmark evaluating Recall@10 and MRR across BM25, Dense, and Hybrid modes on gold query sets.

---

### Asynchronous Job Engine (`patchdiff/jobs/`)

- **`patchdiff/jobs/limits.py`**
  Rate limiting and input validation: validates AppIDs against Steam guidelines and enforces IP-based hourly submission caps.

- **`patchdiff/jobs/queue.py`**
  PostgreSQL job queue implementation using `FOR UPDATE SKIP LOCKED`. Manages stage lifecycles, progress counters in `stages_json`, and stale job heartbeats.

- **`patchdiff/jobs/steam.py`**
  Steam News API client with date pagination and rate-limited HTTP requests (`STEAM_MAX_RPS`).

- **`patchdiff/jobs/pipeline.py`**
  Multi-stage pipeline coordinating post scraping, text segmentation, bullet classification, LLM extraction, embedding generation, and index version bumping.

- **`patchdiff/jobs/worker.py`**
  Continuous worker daemon that polls for queued jobs, processes them through the 6 stages, and sends periodic heartbeats.

---

### Web Application (`app/`)

- **`app/blueprints.py`**
  Flask blueprint registration and PostgreSQL connection pool initialization.

- **`app/api_games.py`**
  REST endpoints for listing tracked games (`GET /api/games`) and submitting new Steam AppIDs for ingestion (`POST /api/games`).

- **`app/api_jobs.py`**
  Endpoints for polling job status and progress (`GET /api/jobs/<job_id>`).

- **`app/dev_server.py`**
  Standalone Flask server serving the static `public/` frontend and local `/api/search`, `/api/stats`, `/api/timeline`, and `/api/record` endpoints for development and testing.

- **`app/templates/`**
  Local development web template (`dev_index.html`).

---

### Test Suite (`tests/`)

- **`tests/test_v2_core.py`**: Unit test suite covering features, classifiers, validators, and search metrics. Database-backed tests (`QueueTest`) run in isolated schemas (`CREATE SCHEMA test_...`) when `DATABASE_URL` is configured.
- **`tests/test_vercel_handler.py`**: Test suite verifying the Vercel serverless search handler (`api/search.py`): HTTP API contract, 400 validation cases, $k$-clamping, game/type filtering, and Cache-Control header presence on 200 and absence on errors.

---

## Database Schema

```mermaid
erDiagram
    games ||--o{ records : "has"
    games ||--o{ jobs : "tracks"
    records ||--o| embeddings : "represented by"

    games {
        text appid PK
        text name
        text slug
        text status
        uuid last_job_id
        timestamptz last_synced_at
        timestamptz created_at
    }

    records {
        text record_id PK
        text appid FK
        text game
        text gid
        text url
        date date
        text post_title
        text version
        int seg_idx
        text section
        text parent
        text text
        text full_text
        text seg_label
        text item
        text item_canon
        text stat
        text change_type
        text old_value
        text new_value
        boolean validated
        text flags
        boolean extracted
        text parent_record_id
        int sub_idx
    }

    embeddings {
        text record_id PK,FK
        text model PK
        vector vec "vector(384)"
        timestamptz created_at
    }

    jobs {
        uuid job_id PK
        text appid FK
        text game
        text status
        text stage
        jsonb stages_json
        text error
        text submitted_by_ip
        timestamptz heartbeat_at
        timestamptz created_at
        timestamptz updated_at
    }

    meta {
        text key PK
        text value
    }
```

---

## REST API Reference

### 1. Search Changes: `GET /api/search`
The primary retrieval endpoint served by Vercel serverless function (and local dev server):

```
GET /api/search?q=recoil&mode=hybrid&k=10&game=730&type=nerf
```

**Query Parameters:**
| Parameter | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `q` | `string` | **Yes** | — | Search query (max 200 characters) |
| `mode` | `string` | No | `hybrid` | Retrieval mode: `hybrid`, `bm25`, or `dense` |
| `k` | `integer` | No | `10` | Number of results to return (clamped to $[1, 50]$) |
| `game` | `string` | No | `""` | Filter by Steam AppID (e.g. `730`) |
| `type` | `string` | No | `""` | Filter by change type (`buff`, `nerf`, `bug_fix`, `new_content`, `other`) |

**Sample Response (HTTP 200):**
```json
{
  "mode": "hybrid",
  "total": 1,
  "results": [
    {
      "record_id": "b3f5f93df273ab1f",
      "game": "730",
      "date": "2024-02-06",
      "version": "1.39.8.7",
      "section": "Gameplay",
      "parent": "AUG",
      "text": "Reduced recoil from 12 to 10",
      "item": "AUG",
      "stat": "recoil",
      "change_type": "buff",
      "old_value": "12",
      "new_value": "10",
      "validated": 1,
      "flags": "",
      "url": "https://store.steampowered.com/news/app/730/view/123",
      "score": 0.03279
    }
  ]
}
```

**Cache Headers (200 OK only):**
```
Cache-Control: public, s-maxage=60, stale-while-revalidate=300
```

### 2. List Games: `GET /api/stats`
Returns indexed games and their extracted record counts (`count > 0`) for populating the game filter dropdown.

**Cache Headers (200 OK only):**
```
Cache-Control: public, s-maxage=3600, stale-while-revalidate=300
```

### 3. Item History Timeline: `GET /api/timeline`
Returns chronological patch history and change-type counts for a specific item and game.

```
GET /api/timeline?item=aug&game=counter-strike-2
```

**Query Parameters:**
| Parameter | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `item` | `string` | **Yes** | Item or canonical item name (max 200 characters) |
| `game` | `string` | **Yes** | Game slug or Steam AppID (`^[a-z0-9-]{1,64}$`) |

**Cache Headers (200 OK only):**
```
Cache-Control: public, s-maxage=60, stale-while-revalidate=300
```

### 4. Record Patch Notes: `GET /api/record`
Fetches a single record's metadata and `full_text` (capped at 20,000 characters) for the patch-notes detail panel.

```
GET /api/record?id=b3f5f93df273ab1f
```

**Query Parameters:**
| Parameter | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `id` | `string` | **Yes** | Record ID (`^[A-Za-z0-9_-]{1,64}$`) |

**Sample Response (HTTP 200):**
```json
{
  "record": {
    "record_id": "b3f5f93df273ab1f",
    "game": "counter-strike-2",
    "date": "2024-02-06",
    "version": "1.39.8.7",
    "post_title": "Release Notes for 2/6/2024",
    "url": "https://store.steampowered.com/news/app/730/view/123",
    "section": "Gameplay",
    "parent": "AUG",
    "text": "Reduced recoil from 12 to 10",
    "full_text": "AUG: Reduced recoil from 12 to 10",
    "full_text_truncated": false,
    "item": "AUG",
    "item_canon": "aug",
    "stat": "recoil",
    "change_type": "nerf",
    "old_value": "12",
    "new_value": "10",
    "validated": true,
    "flags": "",
    "extracted": true
  }
}
```

**Error Responses (no `Cache-Control` header):**
- `400 Bad Request`: missing or invalid `id`
- `404 Not Found`: record does not exist

**Cache Headers (200 OK only):**
```
Cache-Control: public, s-maxage=60, stale-while-revalidate=300
```

---

## Configuration Guide (`.env`)

### Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `DATABASE_URL` | `""` | Supabase PostgreSQL connection string (see pooler guide below) |
| `DB_POOL_MIN` | `1` | Minimum connections maintained by local Flask `psycopg_pool` |
| `DB_POOL_MAX` | `10` | Maximum connections allowed in local Flask `psycopg_pool` |
| `SEARCH_BACKEND` | `local` | Search backend: `local` (Flask server) or `vercel` (serverless endpoint) |
| `SEARCH_API_URL` | `""` | URL to the deployed search API endpoint |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | URL for the OpenAI API endpoint (or local Ollama `/v1`) |
| `LLM_MODEL` | `gpt-4o-mini` | LLM model name for structured extraction and fallback |
| `LLM_API_KEY` | `""` | API authentication key for OpenAI (or dummy value for Ollama) |
| `LLM_BATCH_SIZE` | `8` | Number of change segments to batch in a single LLM prompt |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | FastEmbed ONNX embedding model identifier |
| `EMBED_CACHE_DIR` | `models/embed_cache` | Local directory storing downloaded ONNX model weights |
| `PATCHDIFF_DATA_DIR` | `data` | Directory where scraped post files (`posts.jsonl`) are saved |
| `SEGMENT_MODEL_PATH` | `models/segment_clf.npz` | Path to serialized student classifier weights |
| `SEG_LOW` | `0.35` | Lower threshold for classifier cascade (below = non-change) |
| `SEG_HIGH` | `0.65` | Upper threshold for classifier cascade (above = change) |
| `CASCADE_LLM` | `0` | Enable (`1`) or disable (`0`) LLM fallback for uncertain band |
| `MAX_POSTS_PER_GAME` | `1500` | Maximum announcements to scrape per game |
| `MAX_QUEUE_DEPTH` | `20` | Maximum queued jobs allowed before returning HTTP 503 |
| `MAX_JOBS_PER_IP_PER_HOUR`| `5` | Maximum job submissions allowed per client IP per hour |
| `STALE_HEARTBEAT_SECONDS` | `300` | Inactivity threshold before a running job is requeued |
| `STEAM_MAX_RPS` | `2.0` | Steam News API request rate limit (requests per second) |

---

### Which Connection String to Use

Supabase exposes two pooler ports. Using the correct port for each component is essential:

1. **Session Pooler (Port `5432`)**:
   - Connection URL: `postgresql://postgres.<project-ref>:<password>@aws-0-<region>.pooler.supabase.com:5432/postgres`
   - **Use For**: Local background worker (`scripts/run_worker.py`), running schema migrations (`scripts/init_db.py`), and data migration (`scripts/migrate_sqlite_to_pg.py`).
   - **Why**: Supports full session-level SQL features, schema DDL modifications, prepared statements, and long-running batch ingestion transactions.

2. **Transaction Pooler (Port `6543`) with `prepare_threshold=None`**:
   - Connection URL: `postgresql://postgres.<project-ref>:<password>@aws-0-<region>.pooler.supabase.com:6543/postgres`
   - **Use For**: Local web application (`dev_server.py`) and high-concurrency read/write operations.
   - **Requirement**: Must specify `prepare_threshold=None` in `psycopg` (as implemented in `patchdiff/db.py`) because transaction poolers recycle backend server connections between transactions.

3. **Read-Only Deployed Function (`search_ro` on Port `6543`)**:
   - Connection URL: `postgresql://search_ro:<password>@aws-0-<region>.pooler.supabase.com:6543/postgres`
   - **Use For**: The deployed serverless search function (Vercel Python Function).
   - **Why**: Follows the principle of least privilege. The `search_ro` role has `SELECT`-only permissions on `games`, `records`, `embeddings`, and `meta`. It cannot alter tables, insert records, or view background worker queue jobs.

> [!CAUTION]
> **Password URL-Encoding**: If your Supabase database password contains special characters (e.g. `@`, `:`, `/`, `#`, `?`, `%`, `&`), you **must** URL-encode them (e.g., `#` becomes `%23`, `@` becomes `%40`) to prevent connection string parsing errors.

---

### Local-Only vs. Deployed Variables

To ensure security and minimal bundle size, separate your environment variables:

- **Local-Only Variables** *(Defined in local `.env` for worker & dev server)*:
  - `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_BATCH_SIZE`
  - `PATCHDIFF_DATA_DIR`, `SEGMENT_MODEL_PATH`
  - `MAX_POSTS_PER_GAME`, `MAX_QUEUE_DEPTH`, `MAX_JOBS_PER_IP_PER_HOUR`, `STEAM_MAX_RPS`
  - `DB_POOL_MIN`, `DB_POOL_MAX`
- **Deployed Function Variables** *(Configured in Vercel Dashboard)*:
  - `DATABASE_URL`: Set to the `search_ro` read-only connection string on port `6543`.
  - `EMBED_MODEL`: `BAAI/bge-small-en-v1.5`
  - `EMBED_CACHE_DIR`: `models/embed_cache`

---

## Installation & Quick Start

### 1. Prerequisites
- Python 3.10+
- A Supabase project with the `vector` extension enabled
- An OpenAI API key (with access to `gpt-4o-mini`) or a running local OpenAI-compatible inference server (e.g., Ollama running `qwen2.5:7b-instruct`)

### 2. Install Dependencies
```bash
# Clone the repository
git clone <repository_url>
cd patchdiff_final

# Create and activate a Python virtual environment
python3 -m venv venv
source venv/bin/activate

# Install production and development dependencies
pip install -r requirements-v2.txt

# Copy configuration template
cp .env.example .env
```

### 3. Configure Supabase & Apply Migrations
1. Open your Supabase project dashboard, navigate to **Database $\to$ Extensions**, and enable `vector`.
2. Edit `.env` and configure `DATABASE_URL` using your Supabase session pooler connection string (port 5432).
3. Set your `LLM_API_KEY` in `.env`.
4. Apply versioned schema migrations:
   ```bash
   python scripts/init_db.py
   ```
   *Output: `Database migrations applied successfully.`*

### 4. (Optional) Migrate Existing SQLite Data
If migrating from an existing SQLite database (`data/patchdiff.db`):
```bash
python scripts/migrate_sqlite_to_pg.py --sqlite data/patchdiff.db --dsn "$DATABASE_URL"
```

### 5. Run the Pipeline
Open two terminal windows:

- **Terminal 1: Start the Background Ingestion Worker**
  ```bash
  python scripts/run_worker.py
  ```

- **Terminal 2: Launch the Local Development Server**
  ```bash
  python -m app.dev_server --port 5000
  ```

Open `http://localhost:5000` in your browser to search indexed patch notes and inspect item timelines. To ingest a new game locally, enqueue an AppID via `POST /api/games` or run the ingestion scripts while the worker is running.

---

## Deploying Search to Vercel

The search retrieval service is deployed as a serverless Python function on Vercel behind a static web frontend (`public/`), backed by the shared logic in [`patchdiff/search/service.py`](patchdiff/search/service.py).

> [!IMPORTANT]
> The worker, Steam scraping, and LLM extraction do **not** run on Vercel. They run on your local machine or a dedicated background server. Only the search endpoint is deployed.

### How It Works
- **Git Integration**: The repository is connected to Vercel and deploys automatically upon push to `main`.
- **Function Entrypoint**: Vercel serves the function from `api/search.py` mapping to `GET /api/search`.
- **Static Frontend**: Static assets (`index.html`, `app.js`, `style.css`) are placed under `public/`.
- **Shared Logic**: The function delegates parameter validation, synonym expansion, BM25 indexing, and RRF fusion directly to `patchdiff/search/service.py`.

### Model Weights & Bundle Size Management
- The `BAAI/bge-small-en-v1.5` quantized ONNX model is ~64 MB.
- Root `requirements.txt` contains only pinned runtime search dependencies (`numpy`, `fastembed`, `psycopg[binary]`, `pgvector`, `python-dotenv`), omitting heavy development packages (`openai`, `Flask`, `scikit-learn`).
- Pre-download model weights into `models/embed_cache` during build time via `python scripts/fetch_model.py` to avoid runtime network downloads.

### Vercel Dashboard Checklist

- [ ] **1. Apply Database Migration**: Ensure `supabase/migrations/20261129000001_create_search_ro_role.sql` is applied to create the `search_ro` role.
- [ ] **2. Environment Variables**:
  - `DATABASE_URL`: Supabase Transaction Pooler URL (port 6543) using `search_ro` role (`postgresql://search_ro:<password>@aws-0-<region>.pooler.supabase.com:6543/postgres`).
  - `EMBED_MODEL`: `BAAI/bge-small-en-v1.5`
  - `EMBED_CACHE_DIR`: `models/embed_cache`
- [ ] **3. Function Region**:
  - Select the Vercel compute region physically closest to your Supabase instance (e.g. `sfo1` or `pdx1` for AWS `us-west-2` or `iad1` for AWS `us-east-1`) to minimize network latency.
- [ ] **4. Function Memory & maxDuration**:
  - Memory: Set to **1024 MB** or **2048 MB** (Fluid Compute).
  - Timeout (`maxDuration`): Set to **15 seconds** in `vercel.json`.
- [ ] **5. Firewall & Rate Limiting**:
  - Enable Vercel Firewall rate-limiting on `/api/search` (e.g., maximum 5 requests/sec burst per IP).
- [ ] **6. Spend Limit**:
  - Set a hard spend limit in Vercel Billing and Supabase to eliminate unexpected costs.
- [ ] **7. Deployment Protection**:
  - Ensure standard deployment protection is active on non-production branches.

*(For full architecture documentation, see [docs/vercel_search.md](docs/vercel_search.md)).*

---

## CI/CD & Testing Guide

### GitHub Actions Workflows

- **`ci.yml` (Pull Request Validation)**:
  - Runs on every pull request targeting `main` or `lambda-deployment`.
  - Spins up a `pgvector/pgvector:pg16` Docker service container on port 5432.
  - Lints the codebase using `ruff check .`.
  - Runs database-free unit tests (`FeatureTest`, `ClassifierTest`, `ValidatorTest`, `SearchTest`, `MultiItemTest`).
  - Applies Postgres migrations via `patchdiff.db.migrate()`.
  - Runs database integration and Vercel handler tests (`QueueTest`, `test_vercel_handler.py`).
- **`smoke.yml` (Production Deployment Smoke Test)**:
  - Triggered on successful Production `deployment_status` events.
  - Automatically executes post-deployment smoke tests against the live deployment URL (`python scripts/smoke_search.py`).

---

### Running Tests Locally

#### 1. Database-Free Unit Tests
Tests covering feature extraction, classifiers, anti-hallucination validators, multi-item extraction, and search metrics run in-memory without requiring any database:
```bash
python -m unittest \
  tests.test_v2_core.FeatureTest \
  tests.test_v2_core.ClassifierTest \
  tests.test_v2_core.ValidatorTest \
  tests.test_v2_core.SearchTest \
  tests.test_multi_item.MultiItemTest
```

#### 2. Running Vercel Handler Tests Locally
Runs HTTP contract, 400 validation cases, $k$-clamping, and Cache-Control tests:
```bash
python -m unittest tests.test_vercel_handler
```

#### 3. Running Postgres Integration Tests Locally
Queue tests (`QueueTest`) require a Postgres instance with pgvector enabled.

Start a local pgvector Docker container:
```bash
docker run -d --name patchdiff-pg -p 5432:5432 \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_PASSWORD=postgrespassword \
  -e POSTGRES_DB=patchdiff_test \
  pgvector/pgvector:pg16
```

Run the database integration test suite:
```bash
DATABASE_URL="postgresql://postgres:postgrespassword@localhost:5432/patchdiff_test" \
  python -m unittest tests.test_v2_core.QueueTest tests.test_vercel_handler
```

#### 4. Search Evaluation Benchmark
Evaluate retrieval performance (Recall@10, MRR) across BM25, Dense, and Hybrid modes:
```bash
python -m patchdiff.search.eval_search data/labels/search_gold.jsonl
```

#### 5. Running Search Smoke Tests
Probe the running search service for cold-start timing and 25-request concurrent burst resilience:
```bash
# Against local dev server:
python scripts/smoke_search.py http://localhost:5000/api/search

# Against deployed Vercel endpoint:
python scripts/smoke_search.py https://<your-project>.vercel.app
```

---

## Security Notes

1. **Protect Environment Secrets**:
   - Never commit `.env` or API credentials to git. The `.gitignore` file strictly excludes `.env` and `data/*.db`.
2. **Least-Privilege Database Role**:
   - Deployed search functions must connect using the `search_ro` role. It has `SELECT` access exclusively on `games`, `records`, `embeddings`, and `meta`. It cannot insert or modify rows and has no access to the `jobs` table.
3. **Credential Rotation**:
   - If a database password or API key is ever leaked, rotate it immediately in the Supabase Dashboard and update the secret store.
4. **Public Endpoint Protections**:
   - Input limits: Query strings are strictly limited to 200 characters, $k$ is clamped between 1 and 50, and search mode is whitelisted.
   - WAF / Firewall rate limiting: Rate limit rules (e.g. 5 req/s burst) prevent endpoint abuse.
   - Edge CDN Caching: Repeated identical queries are served directly from the edge cache without hitting function or database compute.
   - Spend Limits: Hard billing caps on Vercel and Supabase prevent unexpected costs.
   - The public demo search endpoint is unauthenticated by design, with all protection handled by rate limits and read-only isolation.

---

## Distillation & Model Training Workflow

To replace the heuristic rule-based bootstrap with the fast NumPy student classifier:

1. **Scrape Training Corpus**:
   Scrape announcements across diverse game genres without writing to the database:
   ```bash
   PYTHONPATH=. python scripts/scrape_corpus.py --appids 730 570 1172470 578080 359550 252490 --max-posts 400
   ```

2. **Generate Teacher Labels**:
   Use a teacher LLM to label segments as `change` or `non_change`:
   ```bash
   python -m patchdiff.distill.label_segments --per-game 40 --model gpt-4o-mini
   ```

3. **Evaluate Cross-Game Generalization**:
   Run Leave-One-Game-Out cross-validation to verify macro-F1 on unseen titles:
   ```bash
   python -m patchdiff.distill.eval_logo
   ```

4. **Train and Export the Student Classifier**:
   Fit logistic regression weights on FastEmbed text embeddings and structural features:
   ```bash
   python -m patchdiff.distill.train_segment_clf
   ```
   This generates `models/segment_clf.npz`. The background worker will automatically load this model on its next run.

---

## Running Tests

PatchDiff v2 includes unit tests covering the classifier, feature extraction, validators, queue management, and hybrid search.

Run the test suite with:
```bash
python -m unittest tests.test_v2_core
```
