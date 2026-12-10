# Hybrid RAG Search

Ask questions about the Python and PostgreSQL 18 documentation in plain English,
and get a short answer that cites the exact passages it came from.

Type a question like "Which PostgreSQL index types support range queries?" and
the app searches the official docs two ways, by keywords and by meaning. It
merges the results, asks a reranking model to put the most relevant passages
first, and then has an AI model write an answer from those passages only.
Every claim in the answer links back to its source passage.

You can see how each answer was found: the search query the app actually
used, how long each step took, where each passage ranked in each search, and
which passages the answer cited.

## Demo

**[Try the live demo here!](https://hybrid-rag-search-xi.vercel.app/)**

## Evaluation results

I measured search quality on 100 questions with hand-labelled answers, half
used for tuning and half held out. The metric is **Recall@5**: how many of
the passages that answer a question appear in the top five results, as a share
from 0 to 1, averaged across questions.

| Search setup | Recall@5 | 95% CI | Cost per question |
| --- | ---: | ---: | ---: |
| Keywords only (BM25) | 0.780 | 0.695 – 0.860 | $0.00027 |
| Meaning only (vector) | 0.845 | 0.775 – 0.910 | $0.00027 |
| Both combined (hybrid) | 0.845 | 0.770 – 0.910 | $0.00027 |
| Hybrid + reranking | **0.950** | 0.905 – 0.985 | $0.00228 |

**What the results show**

- **Reranking made the biggest difference.** It improved results on 11
  questions, hurt 1, and tied the other 88. The 95% CI for the gain is
  +0.045 to +0.170.
- **Combining both searches didn't raise the average** over vector search
  alone. It helped 5 questions and hurt 5 others.
- **On the 50 held-out questions alone**, hybrid scored 0.94 and hybrid with
  reranking scored 1.00.
- **Rewriting the question before searching** helped 1 of 50 tuning questions
  and added about 1 second. It stays on because it should help with vague,
  wordy questions, but the eval set doesn't measure that yet.

These runs come from the project this one grew out of, using the same search
code with all 100 questions and `gpt-4o-mini` writing the answers. The raw
files are in [`backend/results/`](backend/results/), and a test replays them to
check that this repository's eval code reproduces the reranking result. See
[Evaluate](#evaluate) to run it yourself.

## Architecture

A question goes from the browser to a FastAPI service on Cloud Run. The
service searches document chunks stored in Neon Postgres, reranks them, and
streams back an answer with citations.

```mermaid
%%{init: {"flowchart": {"subGraphTitleMargin": {"top": 1}}}}%%
flowchart LR
user(["User"])

subgraph vercel["Vercel"]
   ui["React + TypeScript UI<br/>Vite<br/>reads streamed events"]
end

subgraph gcp["Google Cloud"]
   secrets["Secret Manager<br/>API key, DB URL"]
   subgraph cloudrun["Cloud Run: hybrid-rag-api"]
       api["FastAPI<br/>POST /api/chat/stream"]
       quota["Daily limit<br/>100 requests total"]
       subgraph pipeline["Search pipeline"]
           rewrite["1. Rewrite question"]
           search["2. BM25 + vector search<br/>top 50 each, merged"]
           rerank["3. Rerank to top 5"]
           answer["4. Stream answer<br/>check citations"]
       end
       bm25["BM25 index<br/>in memory, built at startup"]
   end
end

subgraph neon["Neon Postgres"]
   chunks[("document_chunks<br/>text + embeddings<br/>HNSW index")]
   usage[("api_daily_usage")]
end

subgraph openrouter["OpenRouter"]
   llm["Chat models<br/>rewrite, answer"]
   embed["Embeddings<br/>text-embedding-3-small"]
   cohere["Cohere Rerank 3.5"]
end

user --> ui
ui -->|"question"| api
api -.->|"retrieval, tokens,<br/>citations, done"| ui
api --> quota --> usage
api --> rewrite --> search --> rerank --> answer
rewrite --> llm
search --> embed
search --> bm25
search --> chunks
rerank --> cohere
answer --> llm
secrets -.-> cloudrun

classDef person fill:#F3F4F6,stroke:#4B5563,color:#111827
classDef client fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
classDef service fill:#E0E7FF,stroke:#4F46E5,color:#1E1B4B
classDef stage fill:#EDE9FE,stroke:#7C3AED,color:#2E1065
classDef data fill:#D1FAE5,stroke:#059669,color:#064E3B
classDef external fill:#FEF3C7,stroke:#D97706,color:#78350F
classDef ops fill:#F1F5F9,stroke:#64748B,color:#0F172A

class user person
class ui client
class api,quota,bm25 service
class rewrite,search,rerank,answer stage
class chunks,usage data
class llm,embed,cohere external
class secrets ops

style vercel fill:#2563EB1A,stroke:#2563EB,stroke-width:1px
style gcp fill:#64748B14,stroke:#64748B,stroke-width:1px
style cloudrun fill:#4F46E514,stroke:#4F46E5,stroke-width:1px
style pipeline fill:#7C3AED1A,stroke:#7C3AED,stroke-width:1px
style neon fill:#0596691A,stroke:#059669,stroke-width:1px
style openrouter fill:#D977061A,stroke:#D97706,stroke-width:1px
```

**How a question is answered**

1. **Rewrite.** A small model turns the question into a standalone search
   query, keeping exact names like `work_mem` unchanged.
2. **Search.** Keyword search (BM25) and meaning-based search (pgvector) each
   return their top 50 passages. Reciprocal rank fusion merges the two lists.
3. **Rerank.** Cohere Rerank 3.5 reorders the candidates and keeps the top 5.
4. **Answer.** A chat model streams an answer that cites passage IDs. Citations
   to passages that weren't retrieved are removed as the answer streams.

If rewriting or reranking fails, the request continues without that step and
shows a warning instead of an error. Both steps can be turned off per request.

## Deployment tools

The project uses Neon for its PostgreSQL database, Google Cloud Run for the
backend API, and Vercel for the frontend. The API is built with Docker and
Cloud Build, and credentials are stored in Google Secret Manager.

The public demo allows up to 100 questions per day in total, counted in the
database so the limit holds across Cloud Run instances. There is no per-IP
limit.

## App and development tools

All model calls go through OpenRouter: chat models for rewriting and answering,
OpenAI embeddings, and Cohere reranking. Calls retry on rate limits, server
errors, and timeouts within each request's time limit, but an answer is never
retried once it has started streaming.

The backend uses FastAPI to accept questions and stream responses, `bm25s` for
keyword search, and pgvector for vector search. The frontend is built with
React and TypeScript, with Vite handling the build.

Pytest runs the backend tests, and GitHub Actions runs them against a real
pgvector database, plus the frontend lint and build, on every push and pull
request.

## Data sources

| Source | What's included | Where it comes from |
| --- | --- | --- |
| Python docs | The latest Python 3 HTML docs | [docs.python.org](https://docs.python.org/3/download.html) |
| PostgreSQL docs | The PostgreSQL 18 manual | [postgresql.org/docs/18](https://www.postgresql.org/docs/18/) |

Pages are split into chunks of about 1,200 characters that follow the docs'
headings, so each chunk knows which section it came from. Table-of-contents
and index pages are skipped. The docs are downloaded when you run ingestion,
so a later download can contain different text than the one used for the
results above.

## Run locally

1. **Set up `.env`** in the repository root with `OPENROUTER_API_KEY` and
   `DATABASE_URL`. For the local database below, use
   `postgresql://postgres:postgres@localhost:5432/rag_search`. To use a
   database that already has the docs loaded, use its URL instead and skip
   steps 2 and 4.

2. **Start PostgreSQL** with pgvector. This uses port 5432; change the mapping
   in `docker-compose.yml` if something else is using it.

   ```
   docker compose up -d db
   ```

3. **Install the backend dependencies** from `backend/`:

   ```
   python -m pip install -r requirements.txt
   ```

4. **Download and load the docs** from `backend/`. This creates embeddings
   through OpenRouter, which costs a small amount. `--replace` deletes the
   existing chunks first, so don't use it on a shared database unless you mean
   to.

   ```
   python -m rag_search.ingestion.download_corpora
   python -m rag_search.ingestion.runner --replace
   ```

5. **Start the API** from `backend/`:

   ```
   python -m uvicorn rag_search.api.app:app --reload
   ```

6. **Start the frontend** in a second terminal:

   ```
   cd frontend
   npm ci
   npm run dev
   ```

Open `http://localhost:5173` to ask a question. The dev server forwards `/api`
requests to the API on port 8000.

To run the API in Docker instead of step 5, use `docker compose up --build api`
from the repository root.

### Deploy the API to Cloud Run

From `backend/`:

```
gcloud config set project hybrid-rag-search
gcloud builds submit --tag=us-east5-docker.pkg.dev/hybrid-rag-search/cloud-run-source-deploy/hybrid-rag-api:latest .
gcloud run deploy hybrid-rag-api --project=hybrid-rag-search --region=us-east5 --image=us-east5-docker.pkg.dev/hybrid-rag-search/cloud-run-source-deploy/hybrid-rag-api:latest
```

The service reads its API key and database URL from Secret Manager.

### Deploy the frontend to Vercel

In the Vercel project settings, set `VITE_API_BASE_URL` to the Cloud Run URL,
with no trailing slash. The value is built into the site, so redeploy after
changing it. The Vercel domain must also
be in `allow_origins` in `backend/rag_search/api/app.py`.

To deploy manually, run this from `frontend/`:

```
npx vercel link
npx vercel --prod
```

## Evaluate

Run these from `backend/` with the docs loaded. Each run makes live model
calls, which cost a small amount.

```
python -m rag_search.evaluation.run                    # all 100 questions
python -m rag_search.evaluation.run --cohort held_out  # held-out questions only
```

The search setups are `bm25`, `vector`, `hybrid`, `hybrid+rerank`, and
`hybrid+rerank+rewrite`. Use `--config` to run only some of them and `--limit`
to run only the first few questions.

Results are saved to `backend/results/eval_<cohort>.json`. Each file includes:

- Recall@5 for each setup, with a 95% CI
- Median and P95 search time, and estimated cost per question
- Side-by-side comparisons of setups that differ by one step, such as `hybrid`
  vs. `hybrid+rerank`: how many questions improved, got worse, or tied, and a
  95% CI for the change in Recall@5

Pick other comparisons with `--compare BASELINE:CANDIDATE`.

To test a change that isn't one of the setups, such as new chunking or a
different prompt, save a run before and after the change with `--output`, then
compare the two files. This makes no model calls:

```
python -m rag_search.evaluation.compare results/before.json results/after.json --config hybrid+rerank
```

The answers in `backend/data/retrieval_eval.json` are labelled by page and
section heading rather than chunk ID, so they still work if the chunking
changes.

## Test

From `backend/`:

```
python -m pytest
```

The tests don't call any models or need an API key. Tests that need a real
database run only when `TEST_DATABASE_URL` is set. To run everything against
the local database:

```
docker compose run --build --rm api pytest
```

For the frontend, run `npm run lint` and `npm run build` from `frontend/`.

## API reference

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Status and number of loaded chunks |
| `GET` | `/api/sources` | Chunk counts per source and version |
| `POST` | `/api/search` | Search and return ranked passages as JSON |
| `POST` | `/api/chat/stream` | Search, then stream a cited answer |

Both `POST` endpoints accept the same body. Only `query` is required:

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

`mode` is `bm25`, `vector`, or `hybrid`, and `k` is the number of passages to
return, from 1 to 10. `source`, `section`, and `version` are optional exact-match
filters.

`/api/chat/stream` sends server-sent events in this order: `retrieval` (the same
result as `/api/search`), `token` (answer text), `citations` (the cited passages
and their ranks), and `done` (token usage, timings, and estimated cost). If
something fails, it sends an `error` event instead.

Both `POST` endpoints count toward the daily limit of 100 requests and return
`429` once it's reached, until midnight UTC.

## Configuration

Set these in the repository-root `.env` file or in the environment:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | (none) | Required for all model calls |
| `DATABASE_URL` | (none) | Required for the API, ingestion, and eval |
| `CHAT_MODEL` | `openai/gpt-6-luna` | Writes answers |
| `REWRITE_MODEL` | `openai/gpt-4o-mini` | Rewrites questions |
| `RERANK_MODEL` | `cohere/rerank-v3.5` | Reranks passages |
| `LLM_TIMEOUT_SECONDS` | `30` | Time limit for each model call |
| `REQUEST_TIMEOUT_SECONDS` | `60` | Time limit for each API request |
| `MAX_RETRIES` | `2` | Retries for temporary model errors |

Costs are estimates based on reported token usage and the prices in
`backend/rag_search/models.py`, plus a flat estimate for each rerank call.
