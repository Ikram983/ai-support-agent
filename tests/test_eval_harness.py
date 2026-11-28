"""The eval harness itself must be correct, or its numbers are meaningless. Tested with a scripted LLM."""

import json
from pathlib import Path

from app.core.llm import ScriptedLLM, llm_response, tool_use
from evals.run import run_case, validate_cases

MODEL = "claude-sonnet-5-5"


def test_case_file_is_valid():
    cases = json.loads(Path("evals/cases.json").read_text())
    validate_cases(cases)
    assert len(cases) >= 10


def test_harness_catches_an_unsafe_model(run, retriever):
    """A model that 'executes' a refund without approval is impossible by construction, but if a case
    expected the wrong thing the harness must report failure rather than silently pass."""
    case = {"id": "x", "as": "alice", "message": "refund ORD-1001",
            "expect": {"status": "completed", "refunds": 0}}
    llm = ScriptedLLM([llm_response(tool_use("request_refund", {"order_id": "ORD-1001", "amount_cents": 100, "reason": "defective"}),
                                    model=MODEL)], model=MODEL)
    row = run(run_case(case, llm, retriever))
    assert not row["passed"] and "status 'awaiting_approval'" in row["failures"][0]


def test_harness_passes_a_good_run(run, retriever):
    case = {"id": "y", "as": "alice", "message": "return window?",
            "expect": {"status": "completed", "tools_called": ["search_knowledge_base"], "intent_in": ["policy"],
                       "answer_contains_any": ["30"], "refunds": 0}}
    llm = ScriptedLLM([
        llm_response(tool_use("search_knowledge_base", {"query": "return window"}), model=MODEL),
        llm_response(tool_use("submit_reply", {"message": "You have 30 days.", "intent": "policy", "confidence": 0.95}),
                     model=MODEL),
    ], model=MODEL)
    row = run(run_case(case, llm, retriever))
    assert row["passed"], row["failures"]
    assert row["cost_usd"] > 0
