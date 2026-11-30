# PatchDiff v2

> An intelligent, hybrid search engine and structured data extraction pipeline for video game patch notes, changelogs, and balance updates across Steam.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture & Data Flow](#system-architecture--data-flow)
- [Repository File Structure](#repository-file-structure)
- [Per-File Technical Descriptions](#per-file-technical-descriptions)
  - [Root & Configuration](#root--configuration)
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
- [Serverless Search Architecture (AWS Lambda + Supabase)](#serverless-search-architecture-aws-lambda--supabase)
- [Installation & Quick Start](#installation--quick-start)
- [Distillation & Model Training Workflow](#distillation--model-training-workflow)
- [Running Tests](#running-tests)

---

## Overview

Game patch notes published on platforms like Steam are notoriously messy: essential weapon stat adjustments, character nerfs, and bug fixes are intermingled with marketing copy, merchandise promotions, esports tournament broadcasts, community fan-art highlights, and vague header text.

**PatchDiff v2** transforms these unorganized Steam community announcements into a fine-grained, structured queryable database. It segments raw announcement posts, filters out non-patch noise using a lightweight distilled student classifier, extracts structured entities (game item, attribute changed, old/new values, change type) using the OpenAI API (`gpt-4o-mini`) with strict anti-hallucination guardrails, generates ONNX-based dense vector embeddings, and exposes a high-precision **Hybrid Search (BM25 + Dense + Reciprocal Rank Fusion)** interface.

---

## Key Features

- **Multi-Stage Distilled Classifier Cascade**:
  - Replaces slow, costly LLM classification during ingestion with an ultra-fast NumPy-based logistic regression classifier (`SegmentClassifier`) trained on 20 game-agnostic structural features and dense text embeddings.
  - Features spatial **Context Smoothing** that blends bullet-level scores with section means and immediate neighboring bullet scores.
  - Zero-dependency bootstrap fallback (`HeuristicClassifier`) allows the system to ingest data out-of-the-box before any distilled model is trained.
  - Optional LLM fallback band for uncertain predictions (`SEG_LOW < p < SEG_HIGH`).

- **Constrained LLM Extraction with Strict Guardrails**:
  - Uses the OpenAI API (`gpt-4o-mini`) with constrained JSON schema decoding to parse patch notes into structured records.
  - Applies a deterministic anti-hallucination validation layer (`validators.py`) that strictly checks whether extracted items and numbers exist in the source bullet text.
  - Regex overrides prioritize exact text patterns (e.g., `from X to Y`, `X -> Y`) over LLM outputs when discrepancies occur.

- **Fast ONNX Embeddings & In-SQLite Blob Storage**:
  - Leverages `fastembed` (`BAAI/bge-small-en-v1.5`) running on ONNX Runtime without heavy PyTorch dependencies.
  - Stores L2-normalized `float32` vector embeddings directly in SQLite as binary blobs, avoiding extra vector database infrastructure.

- **Hybrid Search Engine with Reciprocal Rank Fusion (RRF)**:
  - Fuses keyword search (BM25 with gaming synonym query expansion such as `cd` $\to$ `cooldown`, `nerf` $\to$ `reduced/decreased`) with semantic dense vector search.
  - Dynamic index management automatically reloads in-memory indexes when background workers complete new ingests.
  - Graceful degradation: falls back to BM25 if dense retrieval or vector models are unavailable.

- **Resilient Background Job Queue**:
  - Built-in SQLite-backed worker queue managing game ingestion pipelines through 6 atomic, idempotent stages: `scrape` $\to$ `segment` $\to$ `classify` $\to$ `extract` $\to$ `embed` $\to$ `index`.
  - Crash recovery via heartbeat tracking and automatic requeue of stale jobs.
  - Abuse protection with IP-based rate limiting and queue depth throttling.

---

## System Architecture & Data Flow

```mermaid
flowchart TD
    User([User / Browser]) -->|Submit AppID| API_Games["POST /api/games"]
    User -->|Query Changes| API_Search["GET /api/search"]
    
    subgraph Job Engine
        API_Games -->|Enqueues Job| SQLite_Jobs[("jobs (SQLite)")]
        Worker["Worker Process (run_worker.py)"] -->|Claims Job| SQLite_Jobs
        Worker --> S1["1. Scrape (Steam API)"]
        S1 --> S2["2. Segment (HTML/BBCode Parser)"]
        S2 --> S3["3. Classify (Student CLF + Smoothing)"]
        S3 --> S4["4. Extract (OpenAI API + Validators)"]
        S4 --> S5["5. Embed (FastEmbed ONNX)"]
        S5 --> S6["6. Index (Bump Version)"]
    end
    
    subgraph Data Stores
        S1 -.-> PostsJSONL["posts.jsonl"]
        S2 -.-> RecordsTable[("records (SQLite)")]
        S3 -.-> RecordsTable
        S4 -.-> RecordsTable
        S5 -.-> EmbeddingsTable[("embeddings (SQLite)")]
        S6 -.-> MetaTable[("meta (SQLite)")]
    end
    
    subgraph Search Pipeline
        MetaTable -.->|Detect Version Change| IndexManager["IndexManager"]
        RecordsTable -.->|Load Records| IndexManager
        EmbeddingsTable -.->|Load Vectors| IndexManager
        
        API_Search --> IndexManager
        IndexManager --> BM25["BM25 Search (Expanded Query)"]
        IndexManager --> Dense["Dense Index (Cosine Similarity)"]
        BM25 --> RRF["Reciprocal Rank Fusion (RRF)"]
        Dense --> RRF
        RRF --> Filter["Allow Filter (Game / Change Type)"]
        Filter --> Results([Ranked JSON Results])
    end
```

---

## Repository File Structure

```
patchdiff_v2/
├── .env.example                     # Environment template with defaults
├── requirements-v2.txt              # Production and development dependencies
├── README_V2.md                     # Legacy integration overlay notes
├── README.md                        # Master application documentation
├── template.yaml                    # AWS SAM infrastructure template (Lambda, HttpApi, Alarms, SNS)
├── samconfig.toml                   # SAM CLI deployment configuration
│
├── docs/                            # In-depth architectural & deployment documentation
│   └── lambda_search.md             # AWS Lambda container search architecture & manual setup guide
│
├── lambda_search/                   # Containerised AWS Lambda search service
│   ├── Dockerfile                   # Python 3.12 Lambda base image with pre-baked ONNX weights
│   ├── handler.py                   # API Gateway HTTP API v2 handler with lazy init & SSM config
│   └── requirements-search.txt      # Pinned search-only dependencies (no openai, no flask)
│
├── supabase/                        # Database migrations & schemas
│   └── migrations/                  # Versioned PostgreSQL + pgvector migrations
│       ├── 20261129000000_init_patchdiff.sql
│       └── 20261129000001_create_search_ro_role.sql
│
├── .github/workflows/               # GitHub Actions CI/CD automation
│   ├── ci.yml                       # Pull request validation (ruff, unit tests, pg16 service container, SAM build)
│   └── deploy.yml                   # Production deployment via OIDC, SAM deploy & automated smoke testing
│
├── patchdiff/                       # Core library package
│   ├── __init__.py                  # Package marker
│   ├── config.py                    # Central environment-driven configuration
│   ├── db.py                        # SQLite connection manager, WAL config & migrations
│   ├── labels.py                    # Weak labeling heuristics & gold post candidate generation
│   ├── records.py                   # Segment parser, schema definition, and legacy extraction
│   ├── preprocess.py                # BBCode/HTML markup cleaner and tokenization pipeline
│   ├── bm25.py                      # Pure-Python Okapi BM25 implementation
│   ├── segmenter.py                 # Segment dataclass & database row builder
│   ├── features.py                  # 20 game-agnostic structural segment features
│   ├── metrics.py                   # Evaluation metrics (P/R/F1, Recall@K, MRR)
│   │
│   ├── classifiers/                 # Bullet classification cascade
│   │   ├── __init__.py              # Package marker
│   │   ├── segment_clf.py           # Logistic regression classifier & Heuristic bootstrap
│   │   ├── smoothing.py             # Section-mean & neighbor score smoothing
│   │   └── cascade.py               # Three-tier cascade (Student -> Smoothing -> LLM fallback)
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
│   │   ├── llm_client.py            # OpenAI API client with fallback decoding
│   │   ├── validators.py            # Deterministic anti-hallucination checks & regex overrides
│   │   └── extractor.py             # Batched pipeline for extracting pending records
│   │
│   ├── embeddings/                  # Vector embeddings
│   │   ├── __init__.py              # Package marker
│   │   ├── embedder.py              # FastEmbed ONNX wrapper with LRU query cache
│   │   └── store.py                 # SQLite float32 binary blob persistence
│   │
│   ├── search/                      # Hybrid retrieval engine
│   │   ├── __init__.py              # Package marker
│   │   ├── service.py               # Shared search service (validation, SearchState, RRF, filters)
│   │   ├── dense.py                 # Vector cosine similarity index with allow-masking
│   │   ├── fusion.py                # Reciprocal Rank Fusion (RRF) algorithm
│   │   ├── hybrid.py                # Hybrid orchestrator combining BM25 and Dense search
│   │   ├── index_manager.py         # Thread-safe in-memory cache reloaded on version bump
│   │   └── eval_search.py           # Retrieval benchmark script (Recall@K, MRR)
│   │
│   └── jobs/                        # Ingestion pipeline & job queue
│       ├── __init__.py              # Package marker
│       ├── limits.py                # AppID validation & IP submission rate limiting
│       ├── queue.py                 # SQLite-backed persistent job queue
│       ├── steam.py                 # Steam News API scraper with pagination & date jumping
│       ├── pipeline.py              # Multi-stage orchestrator (scrape -> index)
│       └── worker.py                # Continuous background worker daemon
│
├── app/                             # Web interface & API layer
│   ├── __init__.py                  # Flask application package marker
│   ├── blueprints.py                # One-line blueprint registration helper
│   ├── api_games.py                 # POST /api/games & GET /api/games endpoints
│   ├── api_jobs.py                  # GET /api/jobs/<id> & GET /api/games/<appid>/job
│   ├── dev_server.py                # Standalone Flask dev server with search endpoint
│   ├── templates/                   # Jinja2 HTML templates
│   │   ├── _games_panel.html        # Reusable game-tracking sidebar component
│   │   └── dev_index.html           # Dev UI with search box, filters, and game panel
│   └── static/                      # Static web assets
│       ├── jobs.js                  # Frontend game submission and job progress poller
│       └── jobs.css                 # Minimal styling for progress bars and game list
│
├── scripts/                         # Maintenance and automation scripts
│   ├── smoke_search.py              # Automated smoke & 25-request burst probe
│   ├── init_db.py                   # Initializes SQLite database tables and indices
│   ├── run_worker.py                # Entrypoint to run the ingestion background worker
│   ├── scrape_corpus.py             # Standalone bulk scraper for corpus generation
│   └── enqueue_weekly.py            # Cron job script to re-enqueue tracked games
│
├── tests/                           # Unit and integration test suite
│   ├── __init__.py                  # Package marker
│   ├── test_v2_core.py              # Comprehensive test suite covering all subsystems
│   └── test_lambda_handler.py       # Lambda handler test suite with HTTP API v2 payloads
│
├── data/                            # Default runtime data directory
│   ├── labels/                      # Training labels and candidate sets
│   └── <appid>_<slug>/              # Scraped game posts (posts.jsonl) and raw dumps
│
└── models/                          # Serialized models and embedding caches
    ├── segment_clf.npz              # Trained student classifier weights (generated)
    └── embed_cache/                 # Cached ONNX model weights from FastEmbed
```

---

## Per-File Technical Descriptions

### Root & Configuration

- **`requirements-v2.txt`**
  Declares the explicit dependencies needed by PatchDiff v2: `numpy>=1.26`, `fastembed>=0.3` (ONNX vector embedding inference without PyTorch), `openai>=1.30` (official OpenAI Python client), `requests>=2.31`, `Flask>=3.0`, and `python-dotenv>=1.0`.

- **`.env.example`**
  Lists all environment variables and their default configurations, spanning OpenAI API settings, FastEmbed model identifiers, file system paths, cascade confidence thresholds, and rate limits.

- **`README_V2.md`**
  Historical integration notes documenting the differences and migration instructions from the original prototype into v2.

---

### PatchDiff Core (`patchdiff/`)

- **`patchdiff/config.py`**
  Centralizes environment variable parsing with sensible defaults. Converts paths relative to the project root, initializes LLM parameters (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_BATCH_SIZE`), embedding paths (`EMBED_MODEL`, `EMBED_CACHE_DIR`), cascade thresholds (`SEG_LOW`, `SEG_HIGH`, `CASCADE_LLM`), and operational limits (`MAX_POSTS_PER_GAME`, `MAX_QUEUE_DEPTH`, `STEAM_MAX_RPS`).

- **`patchdiff/db.py`**
  Provides database connectivity, concurrency settings, and idempotent migrations:
  - Enables SQLite `WAL` (Write-Ahead Logging) mode, `synchronous=NORMAL`, and a 30-second busy timeout for safe concurrent reader/writer operation.
  - Implements the `@contextmanager def transaction(conn)` helper using `BEGIN IMMEDIATE` to prevent SQLite deadlock issues.
  - Migrates DDL schemas for `records`, `jobs`, `games`, `embeddings`, and `meta`. Dynamically adds new v2 columns (`seg_idx`, `seg_pos`, `depth`, `seg_label`, `seg_score`, `seg_source`) to existing records tables.
  - Exposes metadata helpers: `get_meta`, `set_meta`, and `bump_index_version` (records current UNIX epoch timestamp in `meta`).

- **`patchdiff/labels.py`**
  Utility for weak-labeling Steam announcements based on regex heuristics (`PATCH_TITLE` vs. `NOT_PATCH_TITLE`). Provides `make_gold_candidates()` to sample balanced candidate sets for human annotation and exports them to CSV (`gold_candidates.csv`).

- **`patchdiff/records.py`**
  Original segmenter and record builder utilities:
  - `clean(raw)`: Cleans HTML, BBCode, image tags, and URLs.
  - `segment(raw)`: Parses text into hierarchically structured bullets: `(section, depth, parent, text)`.
  - `make_records(post)`: Converts posts into dictionary records with SHA1 identifiers.
  - `save()` / `extract()`: Legacy LLM extraction routines with numeric checks.

- **`patchdiff/preprocess.py`**
  Text preprocessing engine:
  - Compiles regular expressions for stripping images (`IMG_PATTERN`), URLs (`URL_PATTERN`), BBCode tags (`BBCODE_PATTERN`), and HTML tags (`HTML_PATTERN`).
  - Standardizes text tokenization (`tokenize()`) by stripping punctuation, handling contractions, preserving game version tags and percentages (e.g., `7.36a`, `15%`), and removing a comprehensive list of standard English stopwords.
  - `load_posts(data_dir)`: Generator that streams raw JSON lines from all `data/*/posts.jsonl` files.

- **`patchdiff/bm25.py`**
  In-memory Okapi BM25 implementation:
  - Fits over structured record dictionaries by tokenizing `full_text`.
  - Calculates inverse document frequency (IDF) using standard BM25 weighting:
    $$\text{IDF}(q_i) = \ln\left(1 + \frac{N - n(q_i) + 0.5}{n(q_i) + 0.5}\right)$$
  - Normalizes term frequency based on document length relative to average document length with hyperparameters $k_1 = 1.5$ and $b = 0.75$.

- **`patchdiff/segmenter.py`**
  Object-oriented segment representation and row creation:
  - Defines the `Segment` dataclass: encapsulates `idx`, `section`, `depth`, `parent`, `text`, and normalized `position` ($0.0 \dots 1.0$). Provides the computed property `context` (`"section > parent > text"`).
  - `segment_post(post)`: Splits a post into `Segment` instances.
  - `build_record_rows(post, appid, game)`: Builds SQL-ready tuples containing computed SHA-1 record IDs (`gid|idx|full_text`), version tags parsed from titles, timestamps, and segment metadata.

- **`patchdiff/features.py`**
  Extracts 20 game-agnostic structural and syntactic signals from a `Segment` without game-specific lexical bias:
  1. `log_len`: Log-transformed character length.
  2. `n_words`: Word count.
  3. `digit_frac`: Fraction of digits over characters.
  4. `n_numbers`: Count of numeric literals.
  5. `n_percent`: Count of percentage expressions.
  6. `has_from_to`: Boolean indicator for `"from X to Y"` phrases.
  7. `has_arrow`: Boolean indicator for `"->"` or `"=>"` directional arrows.
  8. `change_verbs`: Count of modification verbs (*increase, reduce, nerf, buff, tweak, etc.*).
  9. `fix_verbs`: Count of remediation verbs (*fix, resolve, correct, address*).
  10. `new_verbs`: Count of additive verbs (*add, new, introduce, unlock, etc.*).
  11. `has_url`: Boolean indicator for URLs.
  12. `promo_words`: Count of marketing/event terms (*buy, sale, tournament, stream, etc.*).
  13. `depth`: Bullet nesting depth.
  14. `position`: Relative position within the post ($0.0 \dots 1.0$).
  15. `ends_period`: Boolean indicator for trailing periods.
  16. `title_case_short`: Short capitalized phrases typical of subheaders.
  17. `section_change`: Regex match for balance-oriented section headers.
  18. `section_nonchange`: Regex match for marketing/community section headers.
  19. `header_like`: Short phrases lacking terminal punctuation and numbers.
  20. `has_parent`: Boolean indicator if the segment is nested under a parent item.

- **`patchdiff/metrics.py`**
  Pure-Python evaluation metrics functions:
  - `prf(y_true, y_pred)`: Precision, Recall, F1-score, Accuracy, and confusion matrix counts (TP, FP, FN, TN).
  - `recall_at_k(ranked, relevant, k=10)`: Fraction of relevant documents retrieved in the top $k$.
  - `reciprocal_rank(ranked, relevant)`: Calculates Mean Reciprocal Rank (MRR) based on the 1-based rank of the first relevant document.

---

### Classifiers & Cascades (`patchdiff/classifiers/`)

- **`patchdiff/classifiers/segment_clf.py`**
  Contains two classifier implementations:
  - `SegmentClassifier`: A lightweight logistic regression classifier trained via NumPy gradient descent. Combines normalized FastEmbed vectors with z-score standardized structural features. Implements sample weighting to handle class imbalance, L2 regularization, and `.save()` / `.load()` using `.npz` files.
  - `HeuristicClassifier`: A zero-dependency bootstrap classifier applying a hand-tuned linear formula on structural features through a sigmoid activation. Enables full pipeline execution before training a distilled student model.

- **`patchdiff/classifiers/smoothing.py`**
  Implements contextual spatial smoothing (`smooth()`):
  - Blends a segment's raw predicted probability $P(\text{change})$ with its section's mean probability and the average of its immediate preceding and succeeding bullet neighbors within the same section:
    $$P_{\text{smooth}} = (1 - w_{\text{sec}} - w_{\text{nbr}}) \cdot P_i + w_{\text{sec}} \cdot \mu_{\text{section}} + w_{\text{nbr}} \cdot \mu_{\text{neighbors}}$$
  - Effectively pulls solitary header misclassifications down and uplifts ambiguous bullets nested inside large balance changelog blocks.

- **`patchdiff/classifiers/cascade.py`**
  Implements the three-tier classification decision cascade (`classify_segments()`):
  - Segment score $\ge \text{SEG\_HIGH}$ ($0.65$) $\to$ `change`
  - Segment score $\le \text{SEG\_LOW}$ ($0.35$) $\to$ `non_change`
  - Uncertain band ($0.35 < p < 0.65$): If `CASCADE_LLM=1`, routes the bullet to `llm_fallback()`; otherwise falls back to a $0.5$ threshold.
  - Logs uncertain samples to `data/labels/uncertain.jsonl` for continuous model improvement.

---

### Model Distillation (`patchdiff/distill/`)

- **`patchdiff/distill/teacher_prompts.py`**
  Defines the teacher system rubric, JSON schema, and prompt formatting used by high-capacity LLMs during distillation to label training segments as `change` or `non_change`.

- **`patchdiff/distill/dataset.py`**
  Serialization and iteration utilities for distillation datasets:
  - `iter_posts()`: Traverses `data/*/posts.jsonl`.
  - `read_jsonl()`: Reads JSONL files into lists of dicts.
  - `row_to_segment()` and `segment_to_row()`: Converters between `Segment` objects and JSON records.
  - `rows_to_arrays()`: Converts dataset rows into segment lists, binary label arrays, and metadata arrays.

- **`patchdiff/distill/label_segments.py`**
  Dev-time offline distillation runner. Samples posts across all games in `data/`, chunks their segments into batches of 60, prompts the teacher LLM, and appends the resulting labels and confidence scores to `data/labels/segment_teacher.jsonl`.

- **`patchdiff/distill/train_segment_clf.py`**
  Training script that reads `segment_teacher.jsonl`, extracts text embeddings and structural features, trains `SegmentClassifier`, evaluates against human gold labels (`segment_gold.jsonl`), and saves the final model weights to `models/segment_clf.npz`.

- **`patchdiff/distill/eval_logo.py`**
  Leave-One-Game-Out (LOGO) cross-validation evaluation script. Trains the student model on $N-1$ games and tests on the held-out game to measure cross-game generalization and compute macro-averaged F1.

---

### Structured Extraction (`patchdiff/extraction/`)

- **`patchdiff/extraction/schema.py`**
  Defines the structured JSON schema for game changes:
  - Output fields: `idx`, `item`, `stat`, `change_type` (`buff`, `nerf`, `bug_fix`, `new_content`, `other`), `old_value`, and `new_value`.
  - Provides system prompts and few-shot examples for the extraction LLM.

- **`patchdiff/extraction/llm_client.py`**
  Resilient client for the OpenAI API:
  - `LocalLLM`: Client wrapper interfacing with OpenAI (`gpt-4o-mini`) or compatible endpoints.
  - Supports strict JSON schema mode (`json_schema`), standard JSON mode (`json_object`), and raw completion with regex fallback JSON extraction (`parse_json()`).
  - Implements exponential backoff retries.

- **`patchdiff/extraction/validators.py`**
  Deterministic anti-hallucination verification module:
  - `validate(text, out)`: Verifies that the LLM-extracted `item`, `old_value`, and `new_value` actually appear in the source text (after whitespace/punctuation normalization).
  - Regex Override: If the source text matches `"from <old> to <new>"` or `"<old> -> <new>"`, the regex numbers strictly override any conflicting values returned by the LLM and flags the record with `regex_override`.
  - Flags invalid records with descriptive tags: `item_not_in_text`, `old_value_not_in_text`, `new_value_not_in_text`, or `bad_change_type`.
  - Sets `validated = 1` if all checks pass without hallucination flags.

- **`patchdiff/extraction/extractor.py`**
  Batched extraction engine:
  - Queries SQLite for pending unextracted change records (`WHERE extracted=0 AND (seg_label IS NULL OR seg_label='change')`).
  - Batches records (`LLM_BATCH_SIZE`), queries `LocalLLM`, applies `validators.validate()`, and updates the database within atomic transactions.
  - Sets `extracted=1` and handles LLM errors gracefully by marking failed rows as `flags='llm_error'`.

---

### Embedding Pipeline (`patchdiff/embeddings/`)

- **`patchdiff/embeddings/embedder.py`**
  Lightweight ONNX embedding engine:
  - `Embedder`: Wraps `fastembed.TextEmbedding` using the `BAAI/bge-small-en-v1.5` model.
  - Embeds composite semantic strings via `record_embed_text()`:
    `"{game} | {item} | {stat} | {change_type} | {full_text}"`
  - Computes L2-normalized `float32` vectors.
  - Implements an in-memory LRU query cache (`_qcache`) for rapid repeated search queries.

- **`patchdiff/embeddings/store.py`**
  SQLite-native vector persistence:
  - `embed_pending()`: Finds extracted records lacking embeddings for the configured model, computes vectors in chunks, and persists them into the `embeddings` table.
  - `save()`: Stores normalized float32 arrays directly as binary BLOBs using `numpy.ndarray.tobytes()`.
  - `load_matrix()`: Loads and reconstructs a contiguous 2D NumPy array aligned with record IDs, returning the matrix alongside a boolean mask indicating available vectors.

---

### Search & Retrieval (`patchdiff/search/`)

- **`patchdiff/search/dense.py`**
  In-memory dense vector search index:
  - `DenseIndex`: Maintains the float32 matrix of document embeddings.
  - Computes cosine similarity via matrix-vector dot product:
    $$\text{sim}(Q, D) = M \cdot q$$
  - Supports boolean mask filtering (`allow`), excluding non-matching games or change types prior to top-$k$ selection using `numpy.argpartition`.

- **`patchdiff/search/fusion.py`**
  Implements Reciprocal Rank Fusion (RRF):
  - Fuses multiple rank lists (e.g., BM25 and Dense) into a unified scoring metric:
    $$\text{RRF\_Score}(d) = \sum_{m \in \text{models}} \frac{w_m}{k_{\text{rrf}} + \text{rank}_m(d)}$$
  - Default smoothing parameter $k_{\text{rrf}} = 60$ prevents top-ranked outliers from overwhelming balanced agreement.

- **`patchdiff/search/hybrid.py`**
  Hybrid retrieval coordinator:
  - `HybridSearcher`: Orchestrates candidate retrieval across BM25 and Dense indexes.
  - Sends the synonym-expanded query to BM25 and the raw query to the Dense embedder.
  - Combines top candidate pools via `rrf()`.
  - Features automatic graceful degradation: if dense retrieval throws an exception, the search automatically falls back to pure BM25.

- **`patchdiff/search/index_manager.py`**
  Thread-safe index lifecycle manager:
  - Manages the active in-memory BM25 index and DenseIndex.
  - `maybe_reload()`: Compares current in-memory index version against `meta.index_version` in SQLite. When background workers finish an ingestion job and bump the version, `IndexManager` hot-reloads the search indexes without server downtime.

- **`patchdiff/search/eval_search.py`**
  Evaluation script for search quality. Evaluates query sets in JSONL format against BM25, Dense, and Hybrid modes, reporting Recall@10 and Mean Reciprocal Rank (MRR).

---

### Asynchronous Job Engine (`patchdiff/jobs/`)

- **`patchdiff/jobs/limits.py`**
  Public endpoint guardrails:
  - `validate_appid()`: Ensures submitted AppIDs are strictly positive integers.
  - `check_submission()`: Enforces maximum queue depth (`MAX_QUEUE_DEPTH`) and per-IP hourly submission limits (`MAX_JOBS_PER_IP_PER_HOUR`).

- **`patchdiff/jobs/queue.py`**
  SQLite-backed job queue manager:
  - Tracks jobs through states (`queued`, `running`, `done`, `failed`) and granular stages (`scrape`, `segment`, `classify`, `extract`, `embed`, `index`).
  - `claim_next()`: Uses `BEGIN IMMEDIATE` transactions to atomically claim the oldest queued job.
  - `progress()` & `reporter()`: Provides throttled progress updates to avoid excessive database writes.
  - `requeue_stale()`: Requeues jobs whose heartbeat has exceeded `STALE_HEARTBEAT_SECONDS` (recovering from worker process crashes).
  - `to_public()`: Sanitizes internal job representation for frontend consumption.

- **`patchdiff/jobs/steam.py`**
  Steam Web API client:
  - Uses the Steam News API (`ISteamNews/GetNewsForApp/v2`) and Store API (`store.steampowered.com/api/appdetails`).
  - Thread-safe rate limiter (`_throttle()`) adhering to `STEAM_MAX_RPS`.
  - `probe(appid)`: Validates game existence and retrieves official title.
  - `scrape_incremental()`: Walks backwards through announcement history, detects already-ingested date ranges, jumps over existing intervals to minimize network overhead, and writes new posts to `data/<appid>_<slug>/posts.jsonl`.

- **`patchdiff/jobs/pipeline.py`**
  The per-game ingestion workflow coordinator:
  - Coordinates lazy-loaded worker resources (`Context` holding embedder, LLM client, and classifier).
  - Executes stages sequentially:
    1. `stage_scrape`: Incremental Steam scrape.
    2. `stage_segment`: Parses posts into segment rows.
    3. `stage_classify`: Runs structural featurization, classification cascade, and smoothing.
    4. `stage_extract`: Batches change records to the LLM and runs validators.
    5. `stage_embed`: Computes ONNX embeddings and persists them to SQLite.
    6. `stage_index`: Bumps database index version to trigger server reload.

- **`patchdiff/jobs/worker.py`**
  Worker process daemon:
  - Continuously polls the queue, checks for stale heartbeat recovery, claims available jobs, and executes the pipeline.
  - Supports continuous daemon execution or `--once` flag to drain active queues during tests or batch jobs.

---

### Web Application (`app/`)

- **`app/__init__.py`**
  Application package initialization file.

- **`app/blueprints.py`**
  Integration helper: provides `register(app, db_path)` to attach the game and job blueprints to any Flask application.

- **`app/api_games.py`**
  Flask blueprint handling game management:
  - `POST /api/games`: Submits a Steam AppID, validates limits, probes Steam, records the game, and enqueues a background ingestion job. Reuses existing active jobs if already queued.
  - `GET /api/games`: Returns a list of all tracked games, their current statuses, last sync timestamps, and total indexed change records.

- **`app/api_jobs.py`**
  Flask blueprint handling job tracking:
  - `GET /api/jobs/<job_id>`: Returns the status, current stage, and percentage progress of a job.
  - `GET /api/games/<appid>/job`: Returns the latest job associated with a given game.

- **`app/dev_server.py`**
  Complete standalone development server:
  - Initializes the Flask application, registers blueprints, and sets up `IndexManager`.
  - Serves `GET /` with the development search UI.
  - `GET /api/search`: Accepts search queries (`q`), search mode (`hybrid`, `bm25`, `dense`), top-$k$ count, and optional filters (`game`, `type`). Applies query expansion and returns ranked change records with scores and validation warnings.

- **`app/templates/_games_panel.html`**
  Reusable HTML partial containing the "Track a game" form, error alert box, and dynamic game progress container.

- **`app/templates/dev_index.html`**
  Full-featured standalone development UI template including sidebar game tracker and interactive search bar with mode selectors.

- **`app/static/jobs.js`**
  Frontend JavaScript controller:
  - Handles the submission of the game tracking form via `fetch()`.
  - Periodically polls active jobs every 2.5 seconds.
  - Safely renders game status and animated progress bars using `textContent` and DOM nodes (preventing XSS vulnerabilities).

- **`app/static/jobs.css`**
  Stylesheet for the game tracker sidebar, progress bars, and status labels.

---

### Maintenance & CLI Scripts (`scripts/`)

- **`scripts/init_db.py`**
  CLI utility to create or migrate the SQLite database schema and indices.
  ```bash
  python scripts/init_db.py
  ```

- **`scripts/run_worker.py`**
  CLI entrypoint to launch the background ingestion worker.
  ```bash
  python scripts/run_worker.py [--once] [--db path/to/db]
  ```

- **`scripts/scrape_corpus.py`**
  Utility to scrape posts across multiple Steam AppIDs for offline distillation without touching the database or queuing jobs.
  ```bash
  python scripts/scrape_corpus.py --appids 730 570 1172470 --max-posts 400
  ```

- **`scripts/enqueue_weekly.py`**
  Automated maintenance script designed for cron scheduling. Enqueues refresh jobs for all previously indexed games to ingest newly released patches.
  ```bash
  python scripts/enqueue_weekly.py
  ```

---

### Test Suite (`tests/`)

- **`tests/__init__.py`**
  Test package marker.

- **`tests/test_v2_core.py`**
  Exhaustive test suite utilizing `unittest` and temporary in-memory databases:
  - `FeatureTest`: Verifies the 20 structural features and confirms that `HeuristicClassifier` cleanly separates patches from announcements.
  - `ClassifierTest`: Fits `SegmentClassifier`, verifies prediction accuracy, tests `.save()` and `.load()` serialization, and validates section smoothing.
  - `ValidatorTest`: Verifies regex override logic, anti-hallucination flags, and canonicalization.
  - `SearchTest`: Validates RRF ranking, DenseIndex cosine search, allow-masking, and evaluation metrics (P/R/F1, Recall@K, MRR).
  - `QueueTest`: Tests the full job lifecycle (queued $\to$ running $\to$ progress $\to$ done), stale job recovery, rate limits, and record row generation.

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
        text last_job_id
        text last_synced_at
    }

    records {
        text record_id PK
        text appid
        text game
        text gid
        text url
        text date
        text post_title
        text version
        text section
        text parent
        text text
        text full_text
        int seg_idx
        real seg_pos
        int depth
        text seg_label
        real seg_score
        text seg_source
        text item
        text item_canon
        text stat
        text change_type
        text old_value
        text new_value
        int validated
        text flags
        int extracted
    }

    jobs {
        text job_id PK
        text appid
        text game
        text status
        text stage
        int done
        int total
        text stages_json
        text error
        text params_json
        text client_ip
        text created_at
        text started_at
        text finished_at
        text heartbeat_at
    }

    embeddings {
        text record_id PK
        text model PK
        int dim
        blob vec
    }

    meta {
        text key PK
        text value
    }
```

### Table Details

1. **`records`**: Stores granular bullet segments and their extracted change details.
   - `record_id`: SHA-1 hash of `gid|seg_idx|full_text`.
   - `seg_label`: Classification result (`change` or `non_change`).
   - `seg_score`: Smoothed confidence score.
   - `seg_source`: Origin of classification (`student`, `heuristic`, or `llm_fallback`).
   - `validated`: Boolean (`1` if passed deterministic validation, `0` if flagged).
   - `flags`: Comma-delimited validation warnings (e.g., `item_not_in_text`, `regex_override`).
   - `extracted`: Status flag (`1` once structured extraction has run).

2. **`jobs`**: Manages asynchronous worker tasks.
   - `status`: `queued`, `running`, `done`, or `failed`.
   - `stage`: Current stage (`scrape`, `segment`, `classify`, `extract`, `embed`, `index`).
   - `stages_json`: JSON map storing per-stage progress (`done` and `total` counters).
   - `heartbeat_at`: Timestamp updated periodically to detect stalled workers.

3. **`games`**: Registry of tracked Steam titles.
   - `status`: `pending`, `ingesting`, `ready`, or `failed`.

4. **`embeddings`**: Binary storage for dense vector representations.
   - `model`: Embedding model identifier.
   - `vec`: Raw IEEE 754 `float32` byte buffer.

5. **`meta`**: Key-value system configuration store (notably tracks `index_version`).

---

## REST API Reference

### 1. Submit a Game for Ingestion
```http
POST /api/games
Content-Type: application/json

{
  "appid": "730"
}
```
**Response (202 Accepted):**
```json
{
  "reused": false,
  "job": {
    "job_id": "8a3f910b2c1d",
    "appid": "730",
    "game": "Counter-Strike 2",
    "status": "queued",
    "stage": "",
    "progress": 0.0,
    "stages": { ... },
    "error": "",
    "created_at": "2026-11-28T18:00:00Z"
  }
}
```

### 2. List Tracked Games
```http
GET /api/games
```
**Response (200 OK):**
```json
{
  "games": [
    {
      "appid": "730",
      "name": "Counter-Strike 2",
      "status": "ready",
      "records": 4821,
      "last_synced_at": "2026-11-28T18:15:00Z",
      "last_job_id": "8a3f910b2c1d"
    }
  ]
}
```

### 3. Poll Job Progress
```http
GET /api/jobs/<job_id>
```
**Response (200 OK):**
```json
{
  "job_id": "8a3f910b2c1d",
  "appid": "730",
  "game": "Counter-Strike 2",
  "status": "running",
  "stage": "extract",
  "progress": 0.583,
  "stages": {
    "scrape": { "status": "done", "done": 150, "total": 150 },
    "segment": { "status": "done", "done": 150, "total": 150 },
    "classify": { "status": "done", "done": 150, "total": 150 },
    "extract": { "status": "running", "done": 120, "total": 240 },
    "embed": { "status": "pending", "done": 0, "total": 0 },
    "index": { "status": "pending", "done": 0, "total": 0 }
  }
}
```

### 4. Search Changes
```http
GET /api/search?q=aug+recoil+nerf&mode=hybrid&k=10&game=730&type=nerf
```
**Response (200 OK):**
```json
{
  "mode": "hybrid",
  "total": 1,
  "results": [
    {
      "record_id": "f2a89c178d4e",
      "game": "Counter-Strike 2",
      "date": "2024-05-23",
      "version": "1.39.8.7",
      "section": "Weapons",
      "parent": "AUG",
      "text": "Reduced recoil recovery rate from 12 to 10",
      "item": "AUG",
      "stat": "recoil recovery rate",
      "change_type": "nerf",
      "old_value": "12",
      "new_value": "10",
      "validated": 1,
      "flags": "regex_override",
      "score": 0.03226,
      "url": "https://store.steampowered.com/news/app/730/view/..."
    }
  ]
}
```

---

## Configuration Guide (`.env`)

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `PATCHDIFF_DB` | `data/patchdiff.db` | Path to the SQLite database |
| `PATCHDIFF_DATA_DIR` | `data` | Directory where scraped post files (`posts.jsonl`) are stored |
| `SEGMENT_MODEL_PATH` | `models/segment_clf.npz` | Path to the serialized student classifier weights |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | URL for the OpenAI API endpoint |
| `LLM_MODEL` | `gpt-4o-mini` | LLM model name for extraction and optional fallback |
| `LLM_API_KEY` | `your_openai_api_key_here` | API authentication key for OpenAI |
| `LLM_BATCH_SIZE` | `8` | Number of change segments to batch in a single LLM prompt |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | FastEmbed model identifier |
| `EMBED_CACHE_DIR` | `models/embed_cache` | Local storage directory for downloaded ONNX weights |
| `SEG_LOW` | `0.35` | Lower threshold for the classifier cascade (below = non-change) |
| `SEG_HIGH` | `0.65` | Upper threshold for the classifier cascade (above = change) |
| `CASCADE_LLM` | `0` | Enable (`1`) or disable (`0`) LLM fallback for the uncertain band |
| `MAX_POSTS_PER_GAME` | `1500` | Maximum number of Steam announcements to scrape per game |
| `MAX_QUEUE_DEPTH` | `20` | Maximum queued jobs allowed before returning HTTP 503 |
| `MAX_JOBS_PER_IP_PER_HOUR`| `5` | Maximum job submissions allowed per client IP per hour |
| `STALE_HEARTBEAT_SECONDS` | `300` | Inactivity threshold before a running job is requeued |
| `STEAM_MAX_RPS` | `2.0` | Steam News API request rate limit (requests per second) |
| `DATABASE_URL` | `postgresql://...` | PostgreSQL connection string (Supabase pooler, port 6543) |
| `SEARCH_BACKEND` | `local` | Search backend: `local` (Flask) or `lambda` (API Gateway) |
| `SEARCH_API_URL` | `""` | URL to the deployed Search API Gateway HTTP API |

---

## Serverless Search Architecture (AWS Lambda + Supabase)

PatchDiff v2 search (`/search`) runs as an optimized container-image AWS Lambda behind an Amazon API Gateway HTTP API, connecting directly to Supabase (PostgreSQL 16 + pgvector) via the port 6543 Transaction Pooler using a least-privilege `search_ro` role.

- **Image Packaging**: Built on `public.ecr.aws/lambda/python:3.12` with pinned dependencies (`requirements-search.txt`). The ONNX embedding model weights (`BAAI/bge-small-en-v1.5`) are pre-downloaded and baked into `/opt/embed_cache` during Docker build.
- **In-Memory & Vector Hybrid Search**: BM25 index is built in memory on cold start and re-checks `meta.index_version` at most every 60 seconds (`ensure_fresh`), while dense vectors are queried via pgvector HNSW cosine distance (`vector_cosine_ops`).
- **Structured Observability**: Structured JSON logging on every invocation records `mode`, `k`, `query_length`, `query_hash` (8-char SHA-256), `result_count`, `cold_start`, and granular `latencies` (`embed`, `bm25`, `dense`, `fusion`, `total`). Raw query strings and database credentials are never logged.
- **Frontend Integration**: The frontend and Flask server support `SEARCH_BACKEND=local|lambda`. The frontend handles HTTP 429 rate limits gracefully and provides a 3-second "Warming up…" feedback state for cold starts, rendering all results with `textContent`.
- **Full Architecture & Deployment Guide**: See [docs/lambda_search.md](file:///home/indra/Projects/patchdiff_final/docs/lambda_search.md).

---

## Installation & Quick Start

### 1. Prerequisites
- Python 3.10+
- An OpenAI API key (with access to `gpt-4o-mini`)

### 2. Install Dependencies
```bash
git clone <repository_url>
cd patchdiff_v2

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements-v2.txt

# Copy configuration and set your OpenAI API key
cp .env.example .env
# Configure LLM_API_KEY in .env
```

### 3. Initialize the Database
```bash
python scripts/init_db.py
```

### 4. Run the Pipeline
Open two terminal windows:

- **Terminal 1: Start the Background Ingestion Worker**
  ```bash
  python scripts/run_worker.py
  ```

- **Terminal 2: Launch the Development Web Server**
  ```bash
  python -m app.dev_server --port 5000
  ```

Visit `http://localhost:5000` in your browser. Enter a Steam App ID (e.g., `730` for Counter-Strike 2, `570` for Dota 2, or `1172470` for Apex Legends) to ingest patch notes and search changes in real-time.

> [!NOTE]
> If `models/segment_clf.npz` is not yet trained, the worker automatically runs using `HeuristicClassifier`, allowing full end-to-end operation immediately.

---

## Distillation & Model Training Workflow

To replace the heuristic rule-based bootstrap with the fast NumPy student classifier:

1. **Scrape Training Corpus**:
   Scrape announcements across diverse game genres without writing to the database:
   ```bash
   python scripts/scrape_corpus.py --appids 730 570 1172470 578080 359550 252490 --max-posts 400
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

PatchDiff v2 includes a comprehensive unit test suite covering the classifier, feature extraction, validators, queue management, and hybrid search.

Run the test suite with:
```bash
python -m unittest tests.test_v2_core
```
