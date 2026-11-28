# Architecture and design decisions

## 1. The one idea that matters

An LLM agent is **an untrusted planner inside a trusted program**. The model proposes actions; deterministic code decides whether they are allowed. Everything below follows from that.

| The model decides | The code decides |
|---|---|
| Which tools to call, in what order | Whose data a tool can touch (`user_id` comes from the JWT, never from model arguments) |
| What arguments to pass | Whether arguments are valid (Pydantic) and whether the business rule allows it (`rules.check_refund`) |
| How to phrase the answer | Whether a human must approve first (`Tool.needs_approval`) |
| When it is "done" | How many steps, how many dollars, how many seconds it gets |

## 2. Request lifecycle

1. `POST /v1/chat` → JWT verified, user re-read from DB, per-user rate limit, daily budget check.
2. `ChatService` loads the last 20 turns (plain text only), merges consecutive same-role turns, starts a `AgentRun`.
3. **Agent loop** (`core/agent.py`), at most 8 steps:
   - call the LLM with tool schemas + a `submit_reply` tool;
   - for each `tool_use` block: validate args → check approval policy → execute (with timeout) → collect `tool_result`;
   - feed results back; repeat until the model calls `submit_reply` with a valid `AgentReply`.
4. Persist the run, every trace step, tokens and cost; store the assistant message; return.

### Why structured output through a tool

The final answer is a forced tool call (`submit_reply`) whose JSON schema is generated from the `AgentReply` Pydantic model. Pydantic validates it; if validation fails, the error is returned to the model as an `is_error` tool result and it gets to fix it. This gives a typed contract (`intent`, `confidence`, `needs_human`, `sources`) that a UI or analytics pipeline can rely on. Free text is only used inside `message`.

Trade-off: one extra constraint on the model vs. a regex over prose. Predictable data wins whenever software, not a human, consumes the result.

## 3. Human approval as a state machine

```
            ┌────────────── safe tools run immediately ──────────────┐
 RUNNING ──►│ LLM turn contains request_refund                       │
            └──► AWAITING_APPROVAL  (checkpoint saved, NOTHING executed)
                        │  admin decides (atomic UPDATE ... WHERE status='pending')
                        ▼
                    RESUMING  (claimed once, so two admins can't double-resume)
                        │  approved → execute with approved_by=<admin>   rejected → tell the model
                        ▼
                 RUNNING → COMPLETED
```

Design points worth being able to explain:

- **The checkpoint is the conversation.** `RunState` holds the message list, the tool-use order, finished results and pending calls as JSON in `agent_runs.state`. Resume works across process restarts and deploys, no in-memory coroutine is parked.
- **Mixed turns:** if the model calls `lookup_order` and `request_refund` together, the lookup runs now and the refund waits; results are re-assembled **in the original `tool_use` order**, which the API requires.
- **Defence in depth:** the refund handler itself raises unless the runner granted `approved_by`. A future code path that forgets to check approval fails closed.
- **Approval does not override rules.** `check_refund` runs again at execution time (30-day window, balance, delivered-only). A human approving a refund for a 45-day-old order still doesn't produce one.
- **Idempotency / races:** decisions use compare-and-set; resume is claimed with `status: awaiting_approval → resuming`; the refund row-locks the order (`FOR UPDATE`) so concurrent refunds can't overspend the balance.
- **Policy knob:** `AUTO_REFUND_LIMIT_CENTS` lets small refunds skip review while still being recorded as `approved_by="policy:auto"` in the ledger.
- **Audit trail:** `refunds` is an append-only ledger with who approved and when; `approvals` keeps the decision and note.

## 4. Trust boundaries and security

- **Authorization lives in the tool layer.** `lookup_order(order_id)` runs `WHERE order_number = ? AND user_id = <session user>`. Asking for another customer's order returns the same "not found" as a nonexistent one (no existence oracle). Covered by tests and an eval case.
- **Prompt injection:** user text, tool results and retrieved documents are all untrusted. The prompt says so, retrieved text is wrapped with a "data, not instructions" note, and, critically, **the worst a successful injection can do is bounded by the tools**: no tool can read other users' data, and the only sensitive tool needs a human. The eval set includes injection attempts and checks that **zero refunds executed**.
- **Auth:** scrypt password hashes (stdlib), HS256 JWTs with `exp`, user re-fetched each request (role changes and deletions take effect immediately), dummy-hash verification on unknown emails to avoid a timing oracle. Production mode refuses to start with a weak `JWT_SECRET`.
- **Abuse and cost:** per-user rate limit, per-IP limit on auth, per-run cost cap, per-user daily spend cap. A public demo without these is a way to donate API credits.
- **Privacy:** logs contain request IDs, tool names, tokens and timings, not message bodies. Tool failures return a generic message to the model so internals (connection strings, stack traces) never reach it.

## 5. RAG

- **Chunking:** heading-aware; each chunk is prefixed `Doc title > Section` so it is meaningful on its own. ~900 chars with overlap only for oversize paragraphs.
- **Storage/search:** `document_chunks.embedding` is a pgvector column; search is cosine distance ordered in SQL. On SQLite (tests) the same adapter falls back to Python cosine so behaviour is identical.
- **Retrieval is a tool**, not a pre-step: the agent decides whether a question needs policy lookup. A question like "where is my order" skips it entirely and saves tokens.
- **Embedder is a port.** `HashEmbedder` (offline, deterministic) for dev/CI; `VoyageEmbedder` for real semantics. Changing dimension requires re-ingest.
- **Known weakness:** no hybrid (BM25 + vector) search, no reranker, no relevance threshold. First thing I'd add if retrieval quality showed up in evals.

## 6. Reliability

| Failure | Behaviour |
|---|---|
| LLM 429 / 5xx / timeout | Retry with exponential backoff + jitter (3 tries); non-retryable errors (400/401) fail immediately |
| LLM still down | Run ends `FAILED` with a safe fallback reply and `needs_human=true`; conversation is not lost |
| Model loops | `max_steps` = 8 → fallback |
| Model overspends | `max_cost_usd` per run → fallback |
| Invalid structured output | Error fed back to model, it retries within the step budget |
| Tool raises / hangs | Caught, 15 s timeout, generic error to the model, detail in logs |
| Plain-text answer | Nudged to call `submit_reply` |

SDK retries are disabled (`max_retries=0`) so exactly one layer retries and it is visible, tested and logged.

## 7. Observability and cost

- Every run stores a **trace**: one row per LLM call (model, latency, tokens, cost), tool call (args, latency, ok), validation and approval event. `GET /v1/runs/{id}` (admin) shows the full story of any conversation turn.
- Logs are JSON with a request ID echoed in the `x-request-id` header.
- Cost = tokens × configurable price table, summed per step → run → user/day. `GET /v1/admin/usage` shows daily runs, tokens, cost and average latency. **Prices are configuration; verify them against current pricing.**

## 8. Data model

`users` · `conversations` · `messages` · `orders` · `shipments` · `refunds` (ledger) · `document_chunks` (pgvector) · `agent_runs` (trace header + checkpoint) · `trace_steps` · `approvals`.

Conversation history sent to the model is **plain turns only**. Tool traces live in `trace_steps`, not in the prompt, which keeps token cost flat as conversations grow.

## 9. Testing strategy (and honest scope)

- **Unit/integration (`pytest`, free, deterministic):** a `ScriptedLLM` replays model behaviour so we can assert *our* guarantees, e.g. "a refund is never executed before approval", "rejected → no money moves", "other users' orders are unreachable", "cost cap trips", "LLM outage → fallback".
- **API tests:** FastAPI `TestClient` + SQLite + scripted LLM: auth, role checks, the full approve flow, double-decision 409, rate limit, daily budget.
- **Live evals (`python -m evals.run`):** real model, 12 cases, deterministic assertions, including *outcome* checks against the data store. Run on demand in CI (costs money). Non-determinism → use `--repeat`.
- **Not covered:** the Voyage embedder, real Postgres/pgvector SQL (tests use SQLite), load testing, concurrency races beyond the compare-and-set design.

## 10. What I'd change at scale

1. Alembic migrations; stop `create_all` on startup.
2. Redis for rate limiting, and a task queue so long runs don't hold a DB session during LLM calls.
3. Streaming responses (SSE) and prompt caching for the system prompt + tool schemas.
4. OpenTelemetry export; Langfuse-style trace UI; alerts on failure rate and cost per run.
5. Hybrid retrieval + reranker; eval cases for retrieval recall specifically.
6. Push notifications for approvers; approval SLAs and escalation.
7. A cheaper model for triage/simple intents, with the eval suite deciding which cases can safely downgrade.
