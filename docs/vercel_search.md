# PatchDiff v2: Vercel Serverless Search Architecture & Deployment Guide

This document details the architecture, configuration, deployment procedures, and troubleshooting guidelines for running the PatchDiff search service as a serverless Python Function on Vercel behind a static frontend, backed by Supabase (PostgreSQL 16 + pgvector).

---

## 1. System Architecture

```mermaid
flowchart TD
    Client(["Browser Client"]) -->|"Loads UI (HTML/CSS/JS)"| CDN["Vercel Edge Network / Static CDN"]
    CDN -.->|"Serves static assets"| PublicUI["public/ (index.html, search.js, search.css)"]
    
    Client -->|"GET /api/search?q=...&mode=...&k=..."| VercelFunc["Vercel Serverless Function (api/search.py)"]
    
    subgraph Vercel_Function ["Vercel Python Function Runtime (Python 3.12)"]
        VercelFunc --> Service["patchdiff/search/service.py"]
        Service --> State["SearchState (In-Memory Singleton)"]
        State --> BM25["In-Memory BM25 Index (fit on cold start)"]
        State --> Embedder["FastEmbed ONNX Embedder (BAAI/bge-small-en-v1.5)"]
        State --> RRF["Reciprocal Rank Fusion (k=60)"]
    end
    
    subgraph Supabase ["Supabase (PostgreSQL 16 + pgvector)"]
        Service -->|"Port 6543 Transaction Pooler<br/>(prepare_threshold=None, search_ro role)"| DB[("Supabase Database")]
        DB --> RecordsTable[("records (extracted=true)")]
        DB --> EmbeddingsTable[("embeddings (vector(384) + HNSW)")]
        DB --> MetaTable[("meta (index_version)")]
    end
    
    subgraph Local_Infra ["Local Environment (Ingestion Only - NOT on Vercel)"]
        Worker["Worker Process (run_worker.py)"] --> Pipeline["patchdiff/jobs/pipeline.py"]
        Pipeline --> LLM["OpenAI API / Ollama (gpt-4o-mini)"]
        Pipeline --> Steam["Steam News API"]
        Pipeline -->|"Session Pooler (Port 5432)"| DB
    end
```

### Architecture Highlights
- **Serverless Search Function**: The search endpoint is served via `api/search.py` as a serverless Python function using Python's standard `BaseHTTPRequestHandler` entrypoint, offloading query processing to Vercel compute.
- **Shared Search Service**: Core parameter validation, query synonym expansion, RRF scoring, and result filtering live in [`patchdiff/search/service.py`](file:///home/indra/Projects/patchdiff_final/patchdiff/search/service.py), shared between the deployed function and local development server (`app/dev_server.py`).
- **In-Memory BM25 & ONNX Embeddings**: The BM25 index is built in memory upon function cold start and cached across warm invocations. It re-checks `meta.index_version` at most once every 60 seconds (`ensure_fresh`), rebuilding only when background workers have indexed new records.
- **pgvector HNSW Cosine Search**: Dense embeddings (`vector(384)`) are queried directly via pgvector HNSW cosine distance (`vector_cosine_ops`) or scored against the loaded embedding matrix.
- **Read-Only Database Role (`search_ro`)**: The deployed function connects exclusively via the `search_ro` role to the Supabase Transaction Pooler (port 6543). It has `SELECT` permission only on `games`, `records`, `embeddings`, and `meta`. It cannot modify data or read the `jobs` queue.
- **Separation of Concerns**: Ingestion, Steam scraping, and LLM extraction run locally or on dedicated worker instances; they do **not** run on Vercel.

---

## 2. Model Weights & Function Bundle Strategy

### FastEmbed & ONNX Model Storage
- The search pipeline utilizes the `BAAI/bge-small-en-v1.5` dense embedding model (~64 MB quantized ONNX model).
- Standard Vercel Serverless Function uncompressed bundle size limit is **500 MB** for standard functions.

### Dependency Split
To keep the function bundle lean and within limits, dependencies are strictly split:
- **Root Search Runtime Dependencies (`requirements.txt`)**:
  - `numpy==2.0.2`
  - `fastembed==0.5.1`
  - `psycopg[binary]==3.2.3`
  - `pgvector==0.3.6`
  - `python-dotenv==1.0.1`
  *(Contains no `openai`, `Flask`, or `boto3`).*
- **Full Ingestion Dependencies (`requirements-v2.txt`)**:
  - Contains heavy libraries (`openai`, `Flask`, `requests`, `psycopg-pool`, etc.) used only by local worker, dev server, and distillation. These are excluded from the deployed search function.

### Bundling ONNX Weights
1. **Pre-download during build**: The model weights are downloaded into `models/embed_cache` during build time via `python scripts/fetch_model.py`. The function never downloads weights at request time.
2. **Bundle analysis**: Run `scripts/fetch_model.py` during CI/build to ensure weights and tokenizer are pre-cached before function packaging.

> [!IMPORTANT]
> **Do not rename the lowercase model folder `models/embed_cache/models--qdrant--bge-small-en-v1.5-onnx-q`**: FastEmbed resolves model weights via offline cache matching this exact lowercase path on Linux. Changing the casing causes cache misses and runtime download failures on read-only serverless filesystems.

---

## 3. Vercel Configuration (`vercel.json` & `.vercelignore`)

The configuration specifies serverless functions and bundles only necessary runtime modules:

```json
{
  "framework": null,
  "functions": {
    "api/search.py": {
      "maxDuration": 15,
      "includeFiles": "{models/embed_cache/**,patchdiff/*.py,patchdiff/embeddings/**,patchdiff/search/**}",
      "excludeFiles": "{app/**,tests/**,data/**,scripts/**,lambda_search/**,patchdiff/distill/**,patchdiff/jobs/**}"
    },
    "api/stats.py": {
      "maxDuration": 15,
      "includeFiles": "{patchdiff/*.py,patchdiff/search/timeline_stats.py}",
      "excludeFiles": "{app/**,tests/**,data/**,scripts/**,lambda_search/**,patchdiff/distill/**,patchdiff/jobs/**}"
    },
    "api/timeline.py": {
      "maxDuration": 15,
      "includeFiles": "{patchdiff/*.py,patchdiff/search/timeline_stats.py}",
      "excludeFiles": "{app/**,tests/**,data/**,scripts/**,lambda_search/**,patchdiff/distill/**,patchdiff/jobs/**}"
    }
  }
}
```

> [!NOTE]
> `maxDuration` is set to 15 seconds to allow ample headroom for cold starts (model initialization and BM25 building) on search. While Vercel installs root `requirements.txt` into all functions in the project deployment, `api/stats.py` and `api/timeline.py` do not import the ML stack (`numpy`, `fastembed`, `onnxruntime`, or embedder models are never loaded at runtime), allowing them to start and respond instantly without ML initialization overhead. Region and memory are left to the Vercel dashboard.

Matching `.vercelignore`:
```
app/
tests/
data/
scripts/
lambda_search/
patchdiff/distill/
patchdiff/jobs/
```

---

## 4. Vercel Dashboard Checklist

Before triggering a production build, verify these settings in the Vercel Dashboard:

- [ ] **1. Environment Variables (`Settings -> Environment Variables`)**:
  - `DATABASE_URL`: The Supabase Transaction Pooler connection string using the read-only role (`postgresql://search_ro:<password>@aws-0-<region>.pooler.supabase.com:6543/postgres`).
    > [!IMPORTANT]
    > If the password contains special characters, ensure it is URL-encoded.
  - `EMBED_MODEL`: `BAAI/bge-small-en-v1.5`
  - `EMBED_CACHE_DIR`: `models/embed_cache`

- [ ] **2. Function Region Selection (`Settings -> Functions`)**:
  - Select the Vercel Serverless Function region physically closest to your Supabase PostgreSQL database region (e.g. `sfo1` or `pdx1` for AWS `us-west-2`, `iad1` for AWS `us-east-1`) to minimize database query latency.

- [ ] **3. Function Memory & Compute**:
  - Allocate at least **1024 MB** (or 2048 MB if Fluid Compute is active) to provide sufficient RAM and CPU for ONNX matrix operations.

- [ ] **4. Firewall & Rate Limiting (`Security -> Firewall`)**:
  - Configure a rate limiting rule for `/api/search` (e.g., maximum 5 requests/second burst per IP) to prevent denial-of-wallet and pooler exhaustion.

- [ ] **5. Spend Limit & Alerts (`Settings -> Billing`)**:
  - Set a hard monthly spend cap on both Vercel and Supabase to guard against unexpected traffic spikes.

- [ ] **6. Deployment Protection**:
  - Keep standard Deployment Protection enabled on non-production branches.

---

## 5. Client Behavior & Cold Starts

1. **Warming Up State**:
   Function cold starts take approximately 2 to 4 seconds to load ONNX model weights and construct the in-memory BM25 index. The frontend UI initiates a 3-second timer upon submission:
   ```javascript
   const warmupTimer = setTimeout(() => {
     note.textContent = "Warming up…";
   }, 3000);
   ```
   When the response arrives, the timer is cleared and results are rendered.

2. **HTTP 429 Handling**:
   If the Vercel Firewall or database connection pooler rejects a query, the client displays:
   `"Search is busy, try again in a moment"`

3. **Input Sanitization & XSS Prevention**:
   All result fields (`parent`, `text`, `item`, `stat`, `change_type`, `old_value`, `new_value`, `score`) are rendered exclusively via `textContent` on freshly constructed DOM nodes (`document.createElement`), completely preventing script injection from untrusted community changelogs.

4. **HTTP Edge Caching**:
   HTTP 200 responses return `Cache-Control: public, s-maxage=60, stale-while-revalidate=300`. Error responses (4xx, 5xx) emit no cache headers.

---

## 6. Troubleshooting

| Symptom | Cause | Resolution |
| :--- | :--- | :--- |
| **HTTP 400: `q is required`** | Missing or whitespace-only query parameter. | Provide a non-empty `?q=...` string. |
| **HTTP 400: `Query length must be at most 200 characters`** | Input exceeds 200 characters. | Shorten search query; inputs are clamped to 200 chars. |
| **HTTP 400: `mode must be hybrid, bm25 or dense`** | Invalid mode argument. | Use one of `hybrid`, `bm25`, or `dense`. |
| **HTTP 429: Rate limited** | Client hit Vercel Firewall rule or Supabase pooler limit. | Retry with backoff; verify pooler connection limits. |
| **HTTP 500: Database error** | Invalid credentials, pooler port mismatch, or missing `prepare_threshold=None`. | Check `DATABASE_URL` in Vercel. Ensure port 6543 is used with `prepare_threshold=None`. |
| **HTTP 500: `EMBED_MODEL does not match`** | Configured `EMBED_MODEL` differs from stored vectors. | Run `assert_model_matches(conn, embedder)` check; ensure `EMBED_MODEL` matches the ingested vectors. |
| **Build error: Function exceeds limit** | Bundle exceeds limit. | Verify `includeFiles` / `excludeFiles` in `vercel.json` and check `models/embed_cache` size. |
| **Cold start timeout (>15s)** | Function timed out loading weights or DB cold start. | Ensure Vercel region is co-located with Supabase and model weights are pre-downloaded via `fetch_model.py`. |
