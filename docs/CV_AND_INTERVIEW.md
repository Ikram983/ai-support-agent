# CV bullets and interview prep

## CV project entry

**AI Customer Support Agent** · FastAPI, PostgreSQL/pgvector, Claude API, Docker · [GitHub] · [Live demo]

- Built a tool-using LLM agent that autonomously chooses between order lookup, shipment tracking, RAG over company docs, and refund requests; replies are schema-validated and retried on invalid output.
- Designed a human-in-the-loop approval flow: runs checkpoint to Postgres and pause before refunds, then resume after reviewer approve/reject (atomic compare-and-set; business rules re-checked at execution).
- Enforced authorization in the tool layer (user identity from JWT, not model input) and tested against prompt-injection and cross-account access attempts.
- Productionised with JWT auth, rate limiting, per-run and per-user cost caps, retries with backoff and jitter, JSON logging with request IDs, per-run traces (latency, tokens, USD), Docker, and GitHub Actions CI.
- Wrote an evaluation harness of [12] behavioural cases scored on tool choice and data-store outcomes: [X]% pass over [N] runs, median [Y] s, ~$[Z]/conversation. **(use your measured numbers only)**

## GitHub profile checklist

- Pin the repo; the README top section should explain what it does and show a diagram and a GIF/video.
- Keep the commit history readable (feat/fix/test messages). A single "initial commit" looks like a paste.
- Add a CI badge once the workflow has run green.
- Fill in the eval results table in the README with real numbers.
- Make sure no `.env` or API keys are committed (`.gitignore` covers it; run `git log -p | grep -i "sk-ant"` to be sure).

## Questions you should be ready to answer

**Why a tool call for the final answer instead of asking for JSON?**
Tool schemas are enforced by the API contract and validated by Pydantic; invalid output is fed back as an error so the model can repair it. It gives me a typed result a UI can trust.

**How do you stop the agent doing something dangerous?**
Don't rely on the prompt. The model can only act through tools; tools take identity from the session, enforce business rules in code, and the one sensitive tool refuses to run without `approved_by`. A successful prompt injection is bounded by what the tools allow.

**What happens when a human approves a refund the next day, after a deploy?**
The full run state (messages, pending tool calls, partial results) is JSON in Postgres. Resume re-validates the stored arguments, executes, and continues the loop. No in-memory state.

**Two reviewers click at the same time. What happens?**
The decision is an `UPDATE ... WHERE status='pending'`; one wins, the other gets 409. Resuming the run is claimed with a second compare-and-set, so it executes once.

**How do you know it works?**
Two layers. Deterministic tests with a scripted LLM prove my guarantees (no refund before approval, no cross-account access, fallbacks). A live eval suite measures the model's behaviour on fixed cases including injection attempts, with outcome checks against the data store. It's small, so it's a regression gate, not proof of quality.

**How would you cut cost?**
Prompt caching on the system prompt/tool schemas, plain-text-only history, a cheaper model for simple intents (gated by evals), per-run caps, and retrieval only when the agent decides it needs it.

**What breaks at 100× traffic?**
In-process rate limiter (→ Redis), DB sessions held during LLM calls (→ short transactions or a queue), polling for approvals (→ SSE/WebSocket), `create_all` (→ Alembic), no streaming.

**What are the weaknesses of your RAG?**
Pure vector search, no reranker or hybrid, no relevance threshold, and the default offline embedder is lexical. I'd measure retrieval recall in evals before changing anything.

**Why build the core without FastAPI/SQLAlchemy imports?**
Ports and adapters: the agent depends on `OrderRepo` and `Retriever` protocols. That let me test it with in-memory fakes in milliseconds and run the same evals without a database.

**What would you do differently?**
Add migrations from day one, write retrieval evals earlier, and export OpenTelemetry traces instead of only first-party tables.
