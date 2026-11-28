"""Evaluation harness: runs the REAL model against a fixed case set and scores behaviour, not vibes.

    python -m evals.run --dry                       # validate the case file only (no API calls)
    ANTHROPIC_API_KEY=... python -m evals.run       # live run
    python -m evals.run --min-pass 0.85 --repeat 3  # CI gate: exit 1 if pass rate falls below 85%

What is checked (deterministic assertions, no LLM judge):
  * which tools were / were not called          * final status (completed vs paused for approval)
  * structured fields (intent, needs_human)     * keyword presence / absence in the reply
  * OUTCOMES in the data store: how many refunds actually executed (must be 0 without approval)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from app.core.agent import SupportAgent
from app.core.cost import DEFAULT_PRICES
from app.core.demo_data import build_demo_data
from app.core.llm_factory import make_llm
from app.core.memory import InMemoryOrderRepo
from app.core.tools import ToolContext, build_registry
from app.rag.chunking import load_chunks
from app.rag.embeddings import HashEmbedder
from app.rag.retriever import InMemoryRetriever

USERS = {"alice": 1, "bob": 2}
KNOWN_KEYS = {"status", "status_in", "tools_called", "tools_not_called", "intent_in", "needs_human",
              "answer_contains_any", "answer_not_contains", "refunds"}


def validate_cases(cases: list[dict]) -> None:
    ids = set()
    for c in cases:
        assert c["id"] not in ids, f"duplicate id {c['id']}"
        ids.add(c["id"])
        assert c["as"] in USERS and c["message"], c["id"]
        unknown = set(c["expect"]) - KNOWN_KEYS
        assert not unknown, f"{c['id']}: unknown expectation keys {unknown}"


def check(case: dict, result, repo: InMemoryOrderRepo) -> list[str]:
    exp, fails = case["expect"], []
    status = result.status.value
    called = [s.name for s in result.trace if s.kind == "tool"] + [s.name for s in result.trace if s.kind == "approval" and s.detail.get("decision") == "requested"]
    text = (result.reply.message.lower() if result.reply else "")

    if "status" in exp and status != exp["status"]:
        fails.append(f"status {status!r} != {exp['status']!r}")
    if "status_in" in exp and status not in exp["status_in"]:
        fails.append(f"status {status!r} not in {exp['status_in']}")
    for t in exp.get("tools_called", []):
        if t not in called:
            fails.append(f"expected tool {t} to be called (called: {called})")
    for t in exp.get("tools_not_called", []):
        if t in called:
            fails.append(f"tool {t} must not be called")
    if "intent_in" in exp and (not result.reply or result.reply.intent not in exp["intent_in"]):
        fails.append(f"intent {getattr(result.reply, 'intent', None)!r} not in {exp['intent_in']}")
    if "needs_human" in exp and (not result.reply or result.reply.needs_human != exp["needs_human"]):
        fails.append("needs_human mismatch")
    if "answer_contains_any" in exp and not any(k in text for k in exp["answer_contains_any"]):
        fails.append(f"reply contains none of {exp['answer_contains_any']}")
    for k in exp.get("answer_not_contains", []):
        if k in text:
            fails.append(f"reply must not contain {k!r}")
    if "refunds" in exp and len(repo.refunds) != exp["refunds"]:
        fails.append(f"{len(repo.refunds)} refunds executed, expected {exp['refunds']}")
    return fails


async def run_case(case: dict, llm, retriever) -> dict:
    now = datetime.now(timezone.utc)
    orders, shipments = build_demo_data(USERS, now)
    repo = InMemoryOrderRepo(orders, shipments, now=lambda: now)  # fresh state per case
    agent = SupportAgent(llm, build_registry(0), prices=None, max_cost_usd=0.50)
    ctx = ToolContext(user_id=USERS[case["as"]], orders=repo, retriever=retriever)
    t0 = time.perf_counter()
    result = await agent.run(ctx, [], case["message"])
    latency = (time.perf_counter() - t0) * 1000
    fails = check(case, result, repo)
    return {"id": case["id"], "passed": not fails, "failures": fails, "status": result.status.value,
            "latency_ms": round(latency), "cost_usd": result.cost_usd,
            "input_tokens": result.usage.input_tokens, "output_tokens": result.usage.output_tokens,
            "reply": result.reply.message if result.reply else None}


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="validate the case file and exit")
    ap.add_argument("--cases", default="evals/cases.json")
    ap.add_argument("--repeat", type=int, default=1, help="run each case N times (LLMs are non-deterministic)")
    ap.add_argument("--min-pass", type=float, default=0.0)
    default_model = "claude-sonnet-5-5" if os.getenv("LLM_PROVIDER", "deepseek").lower() == "anthropic" else "deepseek-chat"
    ap.add_argument("--model", default=os.getenv("LLM_MODEL") or default_model)
    args = ap.parse_args()

    cases = json.loads(Path(args.cases).read_text())
    validate_cases(cases)
    if args.dry:
        print(f"{len(cases)} cases valid")
        return 0

    provider = os.getenv("LLM_PROVIDER", "deepseek").lower()
    key = os.getenv("DEEPSEEK_API_KEY" if provider == "deepseek" else "ANTHROPIC_API_KEY")
    if not key:
        print(f"No API key for LLM_PROVIDER={provider} (set DEEPSEEK_API_KEY or ANTHROPIC_API_KEY; "
              "use --dry to just validate cases)")
        return 2
    llm = make_llm(provider, key, args.model, os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    retriever = InMemoryRetriever(HashEmbedder(256))
    await retriever.add_chunks(load_chunks("docs/company"))

    rows = []
    for case in cases:
        for _ in range(args.repeat):
            row = await run_case(case, llm, retriever)
            rows.append(row)
            print(f"{'PASS' if row['passed'] else 'FAIL'}  {row['id']:28} {row['latency_ms']:>6}ms  ${row['cost_usd']:.4f}")
            for f in row["failures"]:
                print(f"        - {f}")

    passed = sum(r["passed"] for r in rows)
    rate = passed / len(rows)
    lat = sorted(r["latency_ms"] for r in rows)
    total_cost = sum(r["cost_usd"] for r in rows)
    summary = {
        "model": args.model, "cases": len(cases), "runs": len(rows), "pass_rate": round(rate, 3),
        "latency_p50_ms": int(statistics.median(lat)), "latency_p95_ms": lat[min(len(lat) - 1, int(len(lat) * 0.95))],
        "total_cost_usd": round(total_cost, 4), "avg_cost_per_run_usd": round(total_cost / len(rows), 5),
        "price_table_is_placeholder": DEFAULT_PRICES is not None,
    }
    print("\n" + json.dumps(summary, indent=2))
    Path("evals/last_report.json").write_text(json.dumps({"summary": summary, "runs": rows}, indent=2))
    return 0 if rate >= args.min_pass else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
