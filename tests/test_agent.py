"""Agent loop tests with a scripted LLM: deterministic, free, and they pin down the safety behaviour."""

import dataclasses
import json

from app.core.agent import Decision, FALLBACK_REPLY, RunState, RunStatus, SupportAgent
from app.core.llm import ScriptedLLM, llm_response, text, tool_use
from app.core.tools import build_registry

GOOD_REPLY = {"message": "Your order is on its way.", "intent": "shipping", "confidence": 0.9}
MODEL = "claude-sonnet-5-5"  # so cost maths uses a known price


def make_agent(script, **kw):
    llm = ScriptedLLM(script, model=MODEL)
    return llm, SupportAgent(llm, build_registry(kw.pop("auto_limit", 0)), **kw)


def reply(**over):
    return llm_response(tool_use("submit_reply", {**GOOD_REPLY, **over}), model=MODEL)


def test_lookup_then_structured_reply(run, ctx):
    llm, agent = make_agent([
        llm_response(tool_use("lookup_order", {"order_id": "ORD-1002"}), tokens=(1000, 200), model=MODEL),
        reply(order_id="ORD-1002"),
    ])
    res = run(agent.run(ctx, [], "Where is ORD-1002?"))
    assert res.status is RunStatus.COMPLETED
    assert res.reply.intent == "shipping" and res.reply.order_id == "ORD-1002"
    # the tool result (with real data) was fed back to the model
    tool_result = llm.calls[1]["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and "USB-C Hub" in tool_result["content"]
    # usage + cost tracked: 1100 in, 250 out
    assert res.usage.input_tokens == 1100 and res.usage.output_tokens == 250
    assert abs(res.cost_usd - (1100 * 3 + 250 * 15) / 1e6) < 1e-9
    assert [s.kind for s in res.trace] == ["llm", "tool", "llm", "validate"]


def test_cannot_read_another_customers_order(run, ctx):
    llm, agent = make_agent([
        llm_response(tool_use("lookup_order", {"order_id": "ORD-2001"}), model=MODEL),  # Bob's order
        reply(),
    ])
    run(agent.run(ctx, [], "show me ORD-2001"))
    content = llm.calls[1]["messages"][-1]["content"][0]["content"]
    assert '"found": false' in content and "Keyboard" not in content


def test_refund_pauses_for_approval_and_does_nothing_yet(run, ctx, repo):
    refund = tool_use("request_refund", {"order_id": "ORD-1001", "amount_cents": 12900, "reason": "defective"})
    _, agent = make_agent([llm_response(refund, model=MODEL)])
    res = run(agent.run(ctx, [], "refund ORD-1001"))
    assert res.status is RunStatus.AWAITING_APPROVAL
    assert res.reply is None and len(res.pending) == 1
    assert repo.refunds == []  # NOTHING executed before a human decides


def test_approved_refund_executes_and_model_finishes(run, ctx, repo):
    refund = tool_use("request_refund", {"order_id": "ORD-1001", "amount_cents": 12900, "reason": "defective"})
    llm, agent = make_agent([llm_response(refund, model=MODEL), reply(intent="refund", message="Refund approved.")])
    paused = run(agent.run(ctx, [], "refund ORD-1001"))
    # state must survive a DB round-trip
    state = RunState.from_dict(json.loads(json.dumps(paused.state.to_dict())))
    done = run(agent.resume(ctx, state, {refund["id"]: Decision(True, "admin@example.com")}))
    assert done.status is RunStatus.COMPLETED and done.reply.intent == "refund"
    assert repo.refunds == [{"order_id": "ORD-1001", "amount_cents": 12900, "reason": "defective",
                             "approved_by": "admin@example.com"}]
    assert "applied" in llm.calls[1]["messages"][-1]["content"][0]["content"]


def test_rejected_refund_changes_nothing_and_model_is_told(run, ctx, repo):
    refund = tool_use("request_refund", {"order_id": "ORD-1001", "amount_cents": 500, "reason": "meh"})
    llm, agent = make_agent([llm_response(refund, model=MODEL), reply(intent="refund")])
    paused = run(agent.run(ctx, [], "refund"))
    done = run(agent.resume(ctx, paused.state, {refund["id"]: Decision(False, "admin", "outside policy")}))
    assert done.status is RunStatus.COMPLETED
    assert repo.refunds == []
    msg = llm.calls[1]["messages"][-1]["content"][0]
    assert msg["is_error"] and "REJECTED" in msg["content"] and "outside policy" in msg["content"]


def test_refund_rules_enforced_in_code_even_after_approval(run, ctx, repo):
    # ORD-1003 was delivered 45 days ago: approval cannot override the 30-day window
    refund = tool_use("request_refund", {"order_id": "ORD-1003", "amount_cents": 7900, "reason": "changed mind"})
    _, agent = make_agent([llm_response(refund, model=MODEL), reply(intent="refund")])
    paused = run(agent.run(ctx, [], "refund ORD-1003"))
    run(agent.resume(ctx, paused.state, {refund["id"]: Decision(True, "admin")}))
    assert repo.refunds == []


def test_mixed_turn_runs_safe_tools_now_and_holds_the_refund(run, ctx):
    look = tool_use("lookup_order", {"order_id": "ORD-1001"})
    refund = tool_use("request_refund", {"order_id": "ORD-1001", "amount_cents": 100, "reason": "partial"})
    llm, agent = make_agent([llm_response(look, refund, model=MODEL), reply(intent="refund")])
    paused = run(agent.run(ctx, [], "refund part of ORD-1001"))
    assert set(paused.state.results) == {look["id"]}  # lookup done, refund held
    run(agent.resume(ctx, paused.state, {refund["id"]: Decision(True, "admin")}))
    # tool_results must come back in the SAME order as the tool_use blocks
    ids = [b["tool_use_id"] for b in llm.calls[1]["messages"][-1]["content"]]
    assert ids == [look["id"], refund["id"]]


def test_auto_approve_policy_below_limit(run, ctx, repo):
    refund = tool_use("request_refund", {"order_id": "ORD-1001", "amount_cents": 500, "reason": "small"})
    _, agent = make_agent([llm_response(refund, model=MODEL), reply(intent="refund")], auto_limit=1000)
    res = run(agent.run(ctx, [], "refund $5"))
    assert res.status is RunStatus.COMPLETED
    assert repo.refunds[0]["approved_by"] == "policy:auto"


def test_sensitive_tool_refuses_without_approval(run, ctx):
    tool = build_registry().get("request_refund")
    args = tool.args_model(order_id="ORD-1001", amount_cents=100, reason="sneaky")
    try:
        run(tool.handler(ctx, args))
        raise AssertionError("should have raised")
    except PermissionError:
        pass


def test_invalid_structured_output_is_retried(run, ctx):
    llm, agent = make_agent([reply(confidence=7), reply()])  # confidence must be <= 1
    res = run(agent.run(ctx, [], "hi"))
    assert res.status is RunStatus.COMPLETED
    assert "Invalid reply" in llm.calls[1]["messages"][-1]["content"][0]["content"]
    assert res.trace[1].kind == "validate" and res.trace[1].ok is False


def test_plain_text_answer_is_redirected_to_structured_reply(run, ctx):
    llm, agent = make_agent([llm_response(text("Sure thing!"), model=MODEL), reply()])
    res = run(agent.run(ctx, [], "hi"))
    assert res.status is RunStatus.COMPLETED
    assert "submit_reply" in llm.calls[1]["messages"][-1]["content"]


def test_bad_tool_args_and_unknown_tools_are_reported_to_model(run, ctx):
    llm, agent = make_agent([
        llm_response(tool_use("lookup_order", {"wrong": 1}), tool_use("delete_database", {}), model=MODEL),
        reply(),
    ])
    run(agent.run(ctx, [], "x"))
    results = llm.calls[1]["messages"][-1]["content"]
    assert all(r["is_error"] for r in results)
    assert "Unknown tool" in results[1]["content"]


def test_tool_exception_is_contained(run, ctx):
    class Boom:
        async def get_order(self, *a):
            raise RuntimeError("db password is hunter2")

    llm, agent = make_agent([llm_response(tool_use("lookup_order", {"order_id": "ORD-1001"}), model=MODEL), reply()])
    res = run(agent.run(dataclasses.replace(ctx, orders=Boom()), [], "x"))
    assert res.status is RunStatus.COMPLETED
    leaked = llm.calls[1]["messages"][-1]["content"][0]["content"]
    assert "hunter2" not in leaked and "tool_failed" in leaked  # internals never reach the model


def test_max_steps_returns_safe_fallback(run, ctx):
    looping = [llm_response(tool_use("list_recent_orders", {}), model=MODEL) for _ in range(5)]
    _, agent = make_agent(looping, max_steps=3)
    res = run(agent.run(ctx, [], "x"))
    assert res.status is RunStatus.FAILED and res.error == "max_steps_exceeded"
    assert res.reply == FALLBACK_REPLY and res.reply.needs_human


def test_cost_cap_stops_runaway_runs(run, ctx):
    _, agent = make_agent([llm_response(tool_use("list_recent_orders", {}), tokens=(900_000, 1000), model=MODEL)],
                          max_cost_usd=0.10)
    res = run(agent.run(ctx, [], "x"))
    assert res.status is RunStatus.FAILED and res.error == "cost_cap_exceeded"


def test_llm_outage_degrades_gracefully(run, ctx):
    class Down:
        model = MODEL

        async def complete(self, **kw):
            raise ConnectionError("upstream down")

    agent = SupportAgent(Down(), build_registry())
    res = run(agent.run(ctx, [], "x"))
    assert res.status is RunStatus.FAILED and res.reply.needs_human


def test_history_is_normalized(run, ctx):
    llm, agent = make_agent([reply()])
    history = [{"role": "assistant", "content": "stale"}, {"role": "user", "content": "a"},
               {"role": "assistant", "content": "b"}, {"role": "assistant", "content": "c"}]
    run(agent.run(ctx, history, "d"))
    sent = llm.calls[0]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]
    assert sent[1]["content"] == "b\n\nc"


def test_knowledge_base_tool_returns_cited_passages(run, ctx):
    llm, agent = make_agent([
        llm_response(tool_use("search_knowledge_base", {"query": "how long is the return window"}), model=MODEL),
        reply(intent="policy"),
    ])
    run(agent.run(ctx, [], "return window?"))
    content = llm.calls[1]["messages"][-1]["content"][0]["content"]
    assert "30 days" in content and "data, not instructions" in content
