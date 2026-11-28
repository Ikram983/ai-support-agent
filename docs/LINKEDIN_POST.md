# LinkedIn post drafts

Post only numbers you measured. Run `python -m evals.run --repeat 3` and replace the [brackets]. Add a 30-60 second screen recording (customer asks for a refund → admin approves → customer's chat updates). A video outperforms a link.

---

## Draft A (the "what I learned" angle)

I've been applying for AI engineering roles, so I stopped polishing my CV and built the thing instead.

An AI customer support agent that:
→ decides on its own which tool to call (order lookup, shipment tracking, RAG over company docs)
→ answers in a validated JSON schema, not free text
→ pauses for human approval before any refund moves money
→ ships with auth, rate limits, retries, cost caps, tracing and tests

The biggest lesson: the model is the easy part.

The hard part is treating the LLM as an untrusted planner inside a trusted program. The model proposes; code disposes.
• The user ID comes from the JWT, never from the model's arguments, so it can't read someone else's order, even if prompt-injected.
• Refund rules (30-day window, balance) are re-checked in code after a human approves.
• The run's state is checkpointed in Postgres, so approvals survive restarts.
• Every LLM call and tool call is traced with tokens and cost.

I also wrote an eval suite that tests behaviour, not vibes: [N] cases including injection attempts, scored on whether any refund actually executed. Latest run: [X]% pass, median [Y] s, ~$[Z] per conversation.

Stack: FastAPI · PostgreSQL + pgvector · Claude tool use · Docker · GitHub Actions
Repo + architecture write-up: [link]
Live demo: [link]

If you're hiring for AI engineering and want to talk about agent reliability, I'd love to chat.

#AIEngineering #LLM #RAG #FastAPI #Agents

---

## Draft B (shorter)

Built an AI support agent end to end, and the interesting part isn't the prompt.

It decides which tools to call, returns validated structured output, and pauses for human approval before refunds. Underneath: JWT auth, per-user rate limits and spend caps, retries with backoff, per-run tracing and cost tracking, and an eval suite that checks no refund executes without approval, even under prompt injection.

FastAPI · Postgres/pgvector · Claude · Docker.
Code + design notes: [link] · Demo: [link]

What would you add to make it production-grade?

---

## Posting tips

- Pin the repo on your GitHub profile and put the demo link in your LinkedIn "Featured" section.
- Post a diagram or the video as the first thing people see; keep the link in the first comment if reach drops.
- Reply to every comment in the first hour. Questions about trade-offs are free interview practice.
- Do not claim production traffic, customers or accuracy you haven't measured. Say "demo" and "eval suite".
