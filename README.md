# hybrid-rag-search

Retrieval-augmented question answering over the Python and PostgreSQL 18
documentation. A query goes through LLM query rewriting, BM25 and vector
search fused with reciprocal rank fusion, and Cohere reranking. Then a model
streams an answer that cites the retrieved passages. A React demo site shows
every stage: the rewritten query, per-stage timings, where each passage ranked
in BM25 and vector search, its rerank score, and which passages the answer
cited.

## How it works

```
question
  │
  ├─ 1. Rewrite      LLM rewrites it as a standalone search query
  │                  (exact identifiers such as work_mem are preserved)
  ├─ 2. Embed        text-embedding-3-small, 1,536 dimensions
  ├─ 3. Retrieve     BM25 top 50  ┐
  │                  pgvector top 50 (HNSW, cosine)  ┘─ RRF (k = 60)
  ├─ 4. Rerank       Cohere Rerank 3.5 reorders the 50 candidates → top 5
  └─ 5. Answer       streamed over SSE; citations are checked against
                     the retrieved chunk IDs while streaming
```

- **BM25** runs in memory with `bm25s`. The API rebuilds the index from
  PostgreSQL at startup.
- **Vector search** uses pgvector with an HNSW cosine index. When a filter is
  set, it uses iterative scans so that enough matching rows survive.
- **Hybrid** fuses the two ranked lists with reciprocal rank fusion. Each hit
  keeps its BM25 rank and vector rank so the UI can show where it came from.
- **Reranking** and **query rewriting** are on by default and can be turned
  off for each request. If either one fails, the request falls back to the
  retrieval order or the original query and returns a warning instead of an
  error.
- **Metadata filters** (source, section, version) apply only when the caller
  sets them. The rewriter also suggests filters, but they are ignored on
  purpose: in evaluation they did not improve recall.
- Model calls go through OpenRouter, with deadline-aware retries for 429, 5xx,
  timeout and connection errors. A stream is never retried after its first
  token.

## Results

These numbers come from the predecessor learning project, run on the same
retrieval code with the bundled 100-question eval set (50 tuning, 50 held
out). Recall@5 counts a question as a hit when a labelled gold passage
appears in the top five results.

| Configuration | Recall@5 | 95% bootstrap CI | Est. cost per query |
|---|---:|---:|---:|
| Hybrid | 0.845 | [0.770, 0.910] | $0.00028 |
| Hybrid + rerank | **0.950** | [0.905, 0.985] | $0.00228 |

The paired gain from reranking was +0.105 Recall@5, with a 95% CI of
[+0.045, +0.170]. Query rewriting added about 1 s and changed recall on one
of the 50 tuning questions. It is kept because it helps with vague, wordy
questions.

To reproduce these numbers in this repository, run the eval described below.

## Run locally

Set `OPENROUTER_API_KEY` and `DATABASE_URL` in `.env`. For the Compose
database, use `postgresql://postgres:postgres@localhost:5432/rag_search`.
Alternatively, point `DATABASE_URL` at a PostgreSQL database with pgvector.
To use an already-ingested Neon database, use its connection URL and skip the
local database and ingestion steps below.

Start the local PostgreSQL database:

```
docker compose up -d db
```

Compose runs PostgreSQL 16 with pgvector, creates the `rag_search` database,
and publishes it on `localhost:5432`. If another local PostgreSQL server uses
that port, change the port mapping in `docker-compose.yml`.

Set up the backend from `backend/`:

```
python -m pip install -r requirements.txt
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

To download and ingest the Python and PostgreSQL documentation, run these
commands from `backend/`. Ingestion creates embeddings through OpenRouter.
`--replace` clears the existing chunks before rebuilding them; do not use it
against a shared or production database unless you intend to replace its
corpus.

```
python -m rag_search.ingestion.download_corpora
python -m rag_search.ingestion.runner --replace
```

Downloaded HTML is stored in `backend/data/corpus/`, which is gitignored.

Start the API from `backend/`:

```
python -m uvicorn rag_search.api.app:app --reload
```

In a second terminal, start the frontend from `frontend/`:

```
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173/`. The Vite dev server proxies `/api` to
`http://localhost:8000`.

To run the API in Docker instead, first ingest the documents into the Compose
database, then run this from the repository root:

```
docker compose up --build api
```

## Deploy the API to Cloud Run

From `backend/`, build and deploy to the existing `hybrid-rag-search` project:

```
gcloud config set project hybrid-rag-search
gcloud builds submit --tag=us-east5-docker.pkg.dev/hybrid-rag-search/cloud-run-source-deploy/hybrid-rag-api:latest .
gcloud run deploy hybrid-rag-api --project=hybrid-rag-search --region=us-east5 --image=us-east5-docker.pkg.dev/hybrid-rag-search/cloud-run-source-deploy/hybrid-rag-api:latest
```

The API uses the existing Secret Manager secrets and Neon database.

## Deploy the frontend to Vercel

From `frontend/`, deploy with:

```
npx vercel link
npx vercel --prod
```

## Evaluate

From `backend/`, with the corpus ingested. Each run makes live embedding,
rewrite, and rerank calls.

```powershell
python -m rag_search.evaluation.run                       # all 100 questions, all configs
python -m rag_search.evaluation.run --cohort held_out     # the 50 held-out questions only
python -m rag_search.evaluation.run --config hybrid --config hybrid+rerank --limit 10
```

The configurations are `bm25`, `vector`, `hybrid`, `hybrid+rerank`, and
`hybrid+rerank+rewrite`. The runner first checks that every gold passage
exists in the ingested corpus. It then writes per-question results and a
summary to `backend/results/eval_<cohort>.json`: mean Recall@5 with a 10,000-
resample bootstrap CI, P50/P95 retrieval latency, and estimated cost per
query.

Gold passages in `backend/data/retrieval_eval.json` are labelled by source,
page path, and section heading rather than chunk ID, so the labels still work
after re-chunking. Keep the `seed` and `held_out` cohorts separate when
checking whether a tuning change generalises.

## Test

From `backend/`:

```powershell
python -m pytest
```

The tests mock the model provider and the database, so they need no API key.
The PostgreSQL round-trip test runs only when `TEST_DATABASE_URL` is set. To
run the whole suite against the Compose database:

```powershell
docker compose run --build --rm api pytest
```

For the frontend, from `frontend/`:

```powershell
npm run lint
npm run build
```

GitHub Actions runs the backend tests against a real pgvector service, plus
the frontend lint and build, on every push and pull request.

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Status and number of loaded chunks |
| `GET` | `/api/sources` | Chunk counts per source and version |
| `POST` | `/api/search` | Run the retrieval pipeline and return ranked hits as JSON |
| `POST` | `/api/chat/stream` | Run retrieval, then stream a cited answer as server-sent events |

Both `POST` endpoints accept:

```json
{
  "query": "Which PostgreSQL index types support range queries?",
  "mode": "hybrid",
  "rerank": true,
  "rewrite": true,
  "k": 5,
  "source": "postgresql",
  "version": "18"
}
```

Only `query` is required. `mode` is `bm25`, `vector`, or `hybrid`, and `k`
can be 1–10. `source`, `section`, and `version` are optional exact-match
filters.

`/api/chat/stream` emits these events in order:

1. `retrieval`: the same payload as `/api/search`.
2. `token`: answer text. Citations are 24-character chunk IDs in brackets.
3. `citations`: the cited chunks that were actually retrieved, with their
   rank.
4. `done`: token usage, time to first token, total time, and estimated cost.

If something fails, the stream sends an `error` event instead.

The two `POST` endpoints share a global limit of 100 requests per UTC day.
The counter is stored atomically in PostgreSQL, so it applies across Cloud Run
instances. When the limit is reached, these endpoints return `429` until
midnight UTC. Health and source-listing `GET` requests are not counted; there
is no per-IP limit.

## Configuration

Set these in the repository-root `.env` file or in the environment:

| Variable | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | (none) | Required for chat, embeddings, rewriting, and reranking |
| `DATABASE_URL` | (none) | Required for the API, ingestion, and eval |
| `CHAT_MODEL` | `openai/gpt-6-luna` | Answer generation |
| `REWRITE_MODEL` | `openai/gpt-4o-mini` | Query rewriting |
| `RERANK_MODEL` | `cohere/rerank-v3.5` | Reranking |
| `LLM_TIMEOUT_SECONDS` | `30` | Timeout for each provider call |
| `REQUEST_TIMEOUT_SECONDS` | `60` | Overall deadline for each API request |
| `MAX_RETRIES` | `2` | Retries for transient provider errors |

Costs are estimates. They are calculated from the provider-reported token
usage and the prices in `rag_search/models.py`, plus a flat estimate for each
rerank call.

## Project layout

```
backend/
  rag_search/
    config.py, providers.py, models.py, request_context.py, store.py
    ingestion/    download, heading-aware chunking, batched embeddings, runner
    retrieval/    bm25, retriever (vector + RRF), reranker, query_rewriter, pipeline
    evaluation/   eval set + Recall@k matching, eval runner
    api/          FastAPI app, request/response schemas, grounded generation
  data/retrieval_eval.json
  tests/
frontend/         Vite + React + TypeScript demo site
docker-compose.yml
```
