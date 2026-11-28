# AI Support Agent

A production-style customer support agent. A customer chats; the agent **decides for itself** which tools to call (order lookup, shipment tracking, company-docs RAG, refund requests), answers in a **validated structured format**, and **pauses for human approval** before any money moves.

Built with FastAPI, PostgreSQL + pgvector, and LLM tool calling (DeepSeek by default; Anthropic Claude via `LLM_PROVIDER=anthropic`). The focus is the engineering around the model: authorization, approvals, retries, rate limits, cost tracking, tracing, evaluation, and deployment.

```mermaid
flowchart LR
    UI[Chat UI / API client] -->|JWT| API[FastAPI]
    API --> RL[Rate limit + daily budget]
    RL --> SVC[ChatService]
    SVC --> AG[Agent loop]
    AG <-->|tool use, retries, cost cap| LLM[(Claude API)]
    AG --> T1[lookup_order / list_orders]
    AG --> T2[get_shipment_status]
    AG --> T3[search_knowledge_base]
    AG --> T4[request_refund]
    T1 & T2 & T4 --> PG[(Postgres)]
    T3 --> VEC[(pgvector)]
    T4 -. paused .-> APPR[Approval queue]
    ADMIN[Human reviewer] -->|approve / reject| APPR
    APPR -->|resume run| AG
    SVC --> TR[(Runs, trace steps, cost)]
```

## What it demonstrates

| Requirement | Where |
|---|---|
| FastAPI backend | `app/main.py`, `app/api/` |
| Postgres for users, conversations, orders, app data | `app/db/models.py` |
| RAG over company documents (pgvector) | `app/rag/`, `app/db/repos.py` (`SqlRetriever`), `docs/company/` |
| Tools for orders and shipments; the **agent decides** | `app/core/tools.py`, `app/core/agent.py` |
| Structured output | `AgentReply` schema, delivered via a forced `submit_reply` tool and validated by Pydantic (retried on invalid output) |
| Human approval before sensitive actions | Run pauses with a serialized checkpoint; admin approves/rejects; run resumes (`agent.resume`, `/v1/approvals`) |
| Authentication | JWT + scrypt password hashing; admin role for approvers |
| Docker | `Dockerfile` (non-root, healthcheck), `docker-compose.yml` (app + pgvector) |
| Tests | `tests/` — agent loop, safety rules, retry, rate limit, RAG, API end-to-end |
| Logging and tracing | JSON logs with request IDs; every LLM call and tool call stored per run (`/v1/runs/{id}`) |
| Retries | Exponential backoff + jitter on 429/5xx/timeouts (`app/core/retry.py`) |
| Rate limits | Per-user chat limiter, per-IP auth limiter, per-user daily spend cap |
| Evaluation | `evals/` — 12 behavioural cases scored on tools called, outcomes in the data store, and safety |
| Cost tracking | Tokens and USD per step, per run, per day (`/v1/admin/usage`), with a hard per-run cap |
| Deployment | `render.yaml` blueprint, Docker image |

## Quickstart

**Docker (recommended)**

```bash
cp .env.example .env            # add DEEPSEEK_API_KEY
docker compose up --build
docker compose exec api python -m scripts.seed      # prints demo logins once
open http://localhost:8000
```

Sign in as `alice@example.com` and try:

- "Where is order ORD-1002?"
- "How long do I have to return something?"
- "The headphones in ORD-1001 are defective, please refund me." → the run pauses. Sign in as `admin@example.com` in another window, approve it, and watch the customer's chat update.
- "What's in order ORD-2001?" → that's Bob's order; the agent can't see it.

**Local without Docker**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
export DEEPSEEK_API_KEY=sk-...           # DATABASE_URL defaults to local SQLite
python -m scripts.seed
uvicorn app.main:app_factory --factory --reload
```

API docs at `/docs`.

## Tests and evaluation

```bash
pytest                              # unit + API tests (no API key, no network)
python -m evals.run --dry           # validate eval cases
python -m evals.run --repeat 3      # LIVE model eval (needs your LLM API key, costs a few cents)
```

`pytest` uses a scripted fake LLM, so it is deterministic and free. It verifies **our** code: that a refund never executes before approval, that other customers' data is unreachable, that invalid structured output is retried, and that cost caps and outages degrade safely. The live eval measures **the model's** behaviour against the same guardrails.

### Eval results

> Fill this in after your first live run, and only publish numbers you measured.

| Model | Cases × repeats | Pass rate | p50 latency | Avg cost / run |
|---|---|---|---|---|
| _your model_ | 12 × 3 | _ | _ | _ |

## Deploy

**Render** (Docker + managed Postgres): push to GitHub → *New → Blueprint* → select the repo. Set `DEEPSEEK_API_KEY` and `ADMIN_EMAILS` in the dashboard, then run `python -m scripts.seed` from the service shell. Check the current free-tier limits and confirm your Postgres plan supports the `vector` extension.
**Alternative:** Fly.io or Railway for the app and Neon/Supabase for Postgres (both support pgvector). Set `DATABASE_URL` to the connection string.

For any public demo keep `DAILY_USER_BUDGET_USD` and `RATE_LIMIT_CHAT_PER_MIN` low; anyone who can sign up can spend your API credits.

## Project layout

```
app/core/     framework-free agent logic (loop, tools, rules, retry, cost, rate limit, auth primitives)
app/rag/      chunking, embedders, in-memory retriever
app/db/       SQLAlchemy models, SQL adapters, pgvector search
app/api/      routes, dependencies, service layer
evals/        live evaluation harness + cases
tests/        unit + API tests
docs/         ARCHITECTURE.md and the company knowledge base used for RAG
```

See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for the design decisions and trade-offs.

## Known limitations (and what I'd do next)

- **Migrations:** tables are created on startup. Production should use Alembic.
- **Rate limiter is in-process:** correct for one instance; use Redis to scale out.
- **Embeddings:** the default `hash` embedder is keyword-ish and exists so dev/tests run offline. Set `EMBED_PROVIDER=voyage` for semantic retrieval (that path is not covered by unit tests).
- **Approval notifications:** the UI polls. Production would push (WebSocket/SSE, Slack).
- **Tracing is first-party:** stored in Postgres. Next step: export OpenTelemetry spans to Langfuse/Honeycomb.
- **Prompt caching and streaming** are not implemented.
- **Eval set is small (12 cases).** It's a regression gate, not proof of quality.
