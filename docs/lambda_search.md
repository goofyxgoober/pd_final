# PatchDiff v2: AWS Lambda Container Search Architecture & Deployment Guide

This document details the architecture, configuration, local testing, and production deployment procedures for running the PatchDiff search service inside a container-image AWS Lambda behind an API Gateway HTTP API.

---

## 1. System Architecture

```mermaid
flowchart TD
    Client([Browser / Client]) -->|Direct Request| APIGW["API Gateway HTTP API (GET /search)"]
    Client -->|Other Routes| Flask["Flask Dev Server (/api/games, /api/jobs)"]
    
    subgraph AWS Lambda ("SearchFunction (Container Image)")
        APIGW --> Handler["handler.handler (Python 3.12)"]
        Handler --> SSM["SSM Parameter Store (DATABASE_URL SecureString)"]
        Handler --> FastEmbed["Baked ONNX Embedder (/opt/embed_cache)"]
        Handler --> BM25["In-Memory BM25 Index (Cold-start build)"]
        Handler --> RRF["Reciprocal Rank Fusion (RRF)"]
    end
    
    subgraph Supabase ("PostgreSQL 16 + pgvector")
        Handler -->|Port 6543 Pooler (search_ro)| DB[("Supabase DB")]
        DB --> RecordsTable[("records")]
        DB --> EmbeddingsTable[("embeddings (HNSW)")]
        DB --> MetaTable[("meta")]
    end
    
    subgraph Monitoring
        Handler --> CloudWatch["CloudWatch Structured JSON Logs & Metrics"]
        CloudWatch --> Alarms["CloudWatch Alarms (Errors, Throttles, Duration p95)"]
        Alarms --> SNS["SNS Topic (AlertEmail)"]
    end
```

### Architecture Highlights
- **Direct Client Access**: The browser client calls API Gateway HTTP API directly when `SEARCH_BACKEND=lambda`, offloading search compute from the Flask application.
- **Baked Embedding Weights**: The ONNX embedding model weights (`BAAI/bge-small-en-v1.5`) are downloaded during container build into `/opt/embed_cache`, eliminating network downloads on Lambda cold start.
- **In-Memory BM25 with Version Caching**: BM25 index is constructed in-memory on cold start. It checks `meta.index_version` at most once every 60 seconds (`ensure_fresh`), rebuilding only if workers have indexed new records.
- **HNSW Vector Search in pgvector**: Dense embeddings are retrieved from Postgres using `vector_cosine_ops` via pgvector HNSW index.
- **Security & Secrets**: Secrets are never logged or baked into images. `DATABASE_URL` is fetched on cold start from AWS SSM Parameter Store as a `SecureString` using a read-only database role (`search_ro`). Raw query texts are never logged; only query length and an 8-character SHA-256 hash are recorded.

---

## 2. Environment Variables & Configuration

### Lambda Environment Variables
| Variable | Description | Example / Default |
| :--- | :--- | :--- |
| `DATABASE_URL_PARAM` | SSM Parameter Store path for the read-only DB connection string | `/patchdiff/demo/database_url` |
| `EMBED_MODEL` | FastEmbed model identifier | `BAAI/bge-small-en-v1.5` |
| `EMBED_CACHE_DIR` | Image path containing baked ONNX model weights | `/opt/embed_cache` |

### Application Environment Variables (`.env`)
| Variable | Description | Example / Default |
| :--- | :--- | :--- |
| `SEARCH_BACKEND` | Switch between local Flask search and Lambda HTTP API | `local` \| `lambda` |
| `SEARCH_API_URL` | Public endpoint for Lambda API Gateway HTTP API | `https://<api-id>.execute-api.<region>.amazonaws.com` |
| `DATABASE_URL` | PostgreSQL connection string (Supabase transaction pooler, port 6543) | `postgresql://search_ro:<pw>@aws-0-us-west-2.pooler.supabase.com:6543/postgres` |

---

## 3. Local Development & Testing

### Running Unit & Integration Tests
```bash
# Run DB-free unit tests
python -m unittest tests.test_v2_core.FeatureTest tests.test_v2_core.ClassifierTest tests.test_v2_core.ValidatorTest tests.test_v2_core.SearchTest

# Run Postgres integration & Lambda handler tests (requires DATABASE_URL in .env)
python -m unittest tests.test_v2_core.QueueTest tests.test_lambda_handler
```

### Building & Running the Docker Image Locally
```bash
# Build the container image
docker build -f lambda_search/Dockerfile -t patchdiff-search:latest .

# Run container with AWS Lambda Runtime Interface Emulator
docker run --rm -p 9000:8080 \
  -e DATABASE_URL="$DATABASE_URL" \
  patchdiff-search:latest

# In another terminal, invoke the lambda function via test event
curl -X POST "http://localhost:9000/2015-03-31/functions/function/invocations" \
  -d '{"queryStringParameters": {"q": "recoil", "mode": "hybrid", "k": "3"}}'
```

### Running the Web Server with Backend Flag
```bash
# Run with local search backend (Flask)
SEARCH_BACKEND=local python -m app.dev_server --port 5000

# Run with Lambda search backend
SEARCH_BACKEND=lambda SEARCH_API_URL="https://<api-id>.execute-api.us-west-2.amazonaws.com" python -m app.dev_server --port 5000
```

### Running the Smoke Test
```bash
# Run smoke test against local dev server
python scripts/smoke_search.py http://localhost:5000/api/search

# Run smoke test against deployed Lambda API Gateway
python scripts/smoke_search.py https://<api-id>.execute-api.us-west-2.amazonaws.com
```

---

## 4. Manual Deployment Checklist (HUMAN Steps)

The automated CI/CD pipeline deploys on push to `main` once these initial one-time AWS and Supabase setup steps are completed:

- [ ] **1. Create the `search_ro` role & apply migration in Supabase**
  1. Open the Supabase SQL Editor.
  2. Choose a strong password for `search_ro`.
  3. Execute [`supabase/migrations/20261129000001_create_search_ro_role.sql`](file:///home/indra/Projects/patchdiff_final/supabase/migrations/20261129000001_create_search_ro_role.sql) replacing `'PLACEHOLDER_SET_OUT_OF_BAND'` with your chosen password:
     ```sql
     create role search_ro with login password 'YOUR_STRONG_PASSWORD';
     grant usage on schema public to search_ro;
     grant select on table games, records, embeddings, meta to search_ro;
     ```

- [ ] **2. Store read-only `DATABASE_URL` in SSM Parameter Store**
  1. Assemble the connection string using Supabase Transaction Pooler (port 6543):
     `postgresql://search_ro:YOUR_STRONG_PASSWORD@aws-0-us-west-2.pooler.supabase.com:6543/postgres?sslmode=require`
  2. Save it as an SSM `SecureString` using the AWS CLI or AWS Console:
     ```bash
     aws ssm put-parameter \
       --name "/patchdiff/demo/database_url" \
       --type "SecureString" \
       --value "postgresql://search_ro:YOUR_STRONG_PASSWORD@aws-0-us-west-2.pooler.supabase.com:6543/postgres?sslmode=require" \
       --overwrite
     ```

- [ ] **3. Configure GitHub Actions OIDC and IAM Deploy Role**
  1. In AWS IAM, ensure GitHub OIDC provider is configured (`token.actions.githubusercontent.com` with audience `sts.amazonaws.com`).
  2. Create an IAM role (e.g., `PatchDiffGitHubDeployRole`) with trust policy allowing `repo:<org>/<repo>:environment:demo`.
  3. Attach permissions to allow CloudFormation, Lambda, API Gateway, CloudWatch, ECR, and IAM pass-role required for SAM deployment.
  4. In your GitHub repository settings, create an Environment named `demo` and configure:
     - **Secrets**:
       - `AWS_ROLE_ARN`: ARN of the created deploy role (`arn:aws:iam::<account-id>:role/PatchDiffGitHubDeployRole`)
     - **Variables**:
       - `AWS_REGION`: Target AWS region (e.g., `us-west-2`)
       - `FRONTEND_ORIGIN`: Allowed origin for CORS (e.g., `https://your-frontend.example.com` or `http://localhost:5000`)
       - `ALERT_EMAIL`: Email address for CloudWatch alarm notifications

- [ ] **4. Create an AWS Budget Alarm**
  1. In AWS Cost Management $\to$ Budgets, create a monthly Cost Budget (e.g., \$10-\$25/month for demo workloads).
  2. Configure threshold email alerts when actual or forecasted spend reaches 80% and 100%.

- [ ] **5. First Manual `sam deploy --guided` & Measure Cold Start**
  1. Run guided deployment locally to provision resources:
     ```bash
     sam build
     sam deploy --guided
     ```
  2. Test the deployed API Gateway endpoint and measure cold start latency:
     ```bash
     curl -w "Total time: %{time_total}s\n" "https://<api-id>.execute-api.us-west-2.amazonaws.com/search?q=recoil&mode=hybrid"
     ```
  3. Set `SEARCH_BACKEND=lambda` and `SEARCH_API_URL=https://<api-id>.execute-api.us-west-2.amazonaws.com` in your production frontend / Flask `.env`.
